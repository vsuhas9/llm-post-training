from llm_evals.sql import execute_sql, exact_match, extract_sql, results_match, score_prediction
from llm_evals.sql.spider import db_path, load_split, schema_ddl


def test_equivalent_queries_match(db):
    s = score_prediction(db, "SELECT T1.name FROM singer AS T1 WHERE T1.country = 'France'",
                         "SELECT name FROM singer WHERE country = 'France'")
    assert s.correct and s.pred_ok and s.gold_rows == 2


def test_wrong_filter_is_wrong(db):
    s = score_prediction(db, "SELECT name FROM singer WHERE country = 'USA'",
                         "SELECT name FROM singer WHERE country = 'France'")
    assert not s.correct and s.pred_ok


def test_order_only_matters_with_order_by(db):
    gold_unordered = "SELECT name FROM singer WHERE age = 30"
    pred_reversed = "SELECT name FROM singer WHERE age = 30 ORDER BY name DESC"
    assert score_prediction(db, pred_reversed, gold_unordered).correct
    gold_ordered = "SELECT name FROM singer ORDER BY age, name"
    assert not score_prediction(db, "SELECT name FROM singer ORDER BY age DESC", gold_ordered).correct
    assert score_prediction(db, "SELECT name FROM singer ORDER BY age ASC, name ASC", gold_ordered).correct


def test_column_order_is_ignored(db):
    s = score_prediction(db, "SELECT country, name FROM singer", "SELECT name, country FROM singer")
    assert s.correct


def test_duplicates_count(db):
    # DISTINCT changes the multiset, so it's not equivalent
    s = score_prediction(db, "SELECT DISTINCT country FROM singer", "SELECT country FROM singer")
    assert not s.correct


def test_float_rounding(db):
    assert score_prediction(db, "SELECT avg(age) FROM singer", "SELECT sum(age) * 1.0 / count(*) FROM singer").correct


def test_errors_are_reported(db):
    s = score_prediction(db, "SELECT nme FROM singer", "SELECT name FROM singer")
    assert not s.correct and not s.pred_ok and "no such column" in s.error
    s = score_prediction(db, "SELECT name FROM singer", "SELECT broken FROM nowhere")
    assert not s.correct and s.error.startswith("gold failed")


def test_read_only_database(db):
    r = execute_sql(db, "DELETE FROM singer")
    assert not r.ok
    assert execute_sql(db, "SELECT count(*) FROM singer").rows == [(4,)]


def test_timeout(db):
    slow = ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
            "SELECT count(*) FROM c")
    r = execute_sql(db, slow, timeout_s=0.3)
    assert not r.ok and r.error == "timeout"


def test_results_match_edge_cases():
    assert results_match([], [], order_matters=False)
    assert not results_match([(1,)], [], order_matters=False)
    assert not results_match([(1, 2)], [(1,)], order_matters=False)
    assert results_match([(2, "a"), (1, "b")], [("b", 1), ("a", 2)], order_matters=False)


def test_exact_match_normalisation():
    assert exact_match("select  NAME from Singer;", "SELECT name FROM singer")
    assert exact_match('SELECT name FROM singer WHERE country = "France"', "SELECT name FROM singer WHERE country='France'")
    assert not exact_match("SELECT name FROM singer WHERE country='france'", "SELECT name FROM singer WHERE country='France'")


def test_extract_sql():
    assert extract_sql("Sure!\n```sql\nSELECT 1;\n```\nDone.") == "SELECT 1;"
    assert extract_sql("The query is: SELECT name FROM singer\n\nThis lists names.") == "SELECT name FROM singer"
    assert extract_sql("WITH t AS (SELECT 1) SELECT * FROM t") == "WITH t AS (SELECT 1) SELECT * FROM t"


def test_spider_loading_and_schema(spider_dir):
    ex = load_split("dev", spider_dir)
    assert len(ex) == 1 and ex[0].db_id == "concert" and ex[0].id == "dev-0"
    ddl = schema_ddl(db_path("concert", spider_dir), sample_rows=2)
    assert "CREATE TABLE singer" in ddl and "CREATE TABLE concert" in ddl and "example rows" in ddl
