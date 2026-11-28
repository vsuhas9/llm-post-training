from sql_case import filters


def test_execution_filter(spider_dir, monkeypatch):
    monkeypatch.setattr(filters, "_spider_root", lambda: spider_dir)
    rec = {"db_id": "concert", "gold_sql": "SELECT name FROM singer WHERE country = 'France'"}
    assert filters.keep_if_correct(rec, "```sql\nSELECT T1.name FROM singer AS T1 WHERE T1.country = 'France'\n```")
    assert not filters.keep_if_correct(rec, "```sql\nSELECT name FROM singer\n```")
    assert not filters.keep_if_correct(rec, "SELECT nme FROM singer")
    assert filters.keep_if_valid(rec, "SELECT name FROM singer")
    assert not filters.keep_if_valid(rec, "I don't know")
