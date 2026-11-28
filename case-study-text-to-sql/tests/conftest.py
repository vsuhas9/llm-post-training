import sqlite3
from pathlib import Path

import pytest


@pytest.fixture()
def spider_dir(tmp_path: Path) -> Path:
    """A miniature Spider layout: dev.json + database/<db_id>/<db_id>.sqlite."""
    root = tmp_path / "spider_data"
    db_dir = root / "database" / "concert"
    db_dir.mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "concert.sqlite")
    conn.executescript("""
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER);
        CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, singer_id INTEGER, year INTEGER, venue TEXT,
                              FOREIGN KEY (singer_id) REFERENCES singer(singer_id));
        INSERT INTO singer VALUES (1,'Ana','France',30),(2,'Bo','USA',45),(3,'Cy','France',22),(4,'Di','Japan',30);
        INSERT INTO concert VALUES (1,1,2014,'Paris'),(2,1,2015,'Lyon'),(3,2,2015,'NYC'),(4,3,2016,'Paris');
    """)
    conn.commit()
    conn.close()
    import json
    dev = [{"db_id": "concert", "question": "How many singers?", "query": "SELECT count(*) FROM singer"},
           {"db_id": "concert", "question": "Names of singers from France?", "query": "SELECT name FROM singer WHERE country = 'France'"}]
    train = [{"db_id": "concert", "question": f"Singers older than {a}?", "query": f"SELECT name FROM singer WHERE age > {a}"}
             for a in (20, 25, 30, 40)]
    (root / "dev.json").write_text(json.dumps(dev))
    (root / "train_spider.json").write_text(json.dumps(train))
    return root


@pytest.fixture()
def db(spider_dir: Path) -> Path:
    return spider_dir / "database" / "concert" / "concert.sqlite"
