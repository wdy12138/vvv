from __future__ import annotations

from contextlib import closing


class MySQLDialogueIndex:
    name = "mysql_ngram"

    def __init__(self, connect):
        self.connect = connect
        self.initialized = False

    def initialize(self):
        if self.initialized:
            return
        with closing(self.connect()) as db, db:
            size = db.execute("SELECT @@ngram_token_size AS size").fetchone()["size"]
            if not 1 <= size <= 3:
                raise ValueError("MySQL ngram_token_size 超过三字符，无法按三元组召回")
            db.execute("SET SESSION innodb_ft_enable_stopword = OFF")
            db.execute("""
                CREATE TABLE IF NOT EXISTS dialogue_ngram_episode (
                    episode_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin PRIMARY KEY,
                    version VARCHAR(300) NOT NULL,
                    FOREIGN KEY (episode_id) REFERENCES video_episodes(public_id) ON DELETE CASCADE
                ) ENGINE=InnoDB
                """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS dialogue_ngram_segment (
                    segment_key CHAR(64) CHARACTER SET ascii COLLATE ascii_bin PRIMARY KEY,
                    episode_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
                    normalized VARCHAR(500) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL,
                    FOREIGN KEY (episode_id) REFERENCES dialogue_ngram_episode(episode_id) ON DELETE CASCADE,
                    FULLTEXT KEY dialogue_ngram_text (normalized) WITH PARSER ngram
                ) ENGINE=InnoDB
                """)
        self.initialized = True

    def sync(self, source, episode_id: str | None = None):
        count = 0
        versions = dict(source.execute("SELECT episode_id, version FROM indexed_dialogue"))
        with closing(self.connect()) as db, db:
            scope = "WHERE e.public_id = ?" if episode_id is not None else ""
            args = (episode_id,) if episode_id is not None else ()
            rows = db.execute(f"""
                SELECT e.public_id AS episode_id, i.version
                FROM video_episodes e LEFT JOIN dialogue_ngram_episode i ON i.episode_id = e.public_id
                {scope}
                ORDER BY e.public_id
                """, args).fetchall()
            if any(row["episode_id"] not in versions for row in rows):
                raise ValueError("部分分集的 SQLite 字幕索引尚未就绪")
            for row in rows:
                ref = row["episode_id"]
                version = versions[ref]
                if row["version"] == version:
                    continue
                db.execute("""
                    INSERT INTO dialogue_ngram_episode (episode_id, version) VALUES (?, ?)
                    ON DUPLICATE KEY UPDATE version = ?
                    """, (ref, version, version))
                db.execute("DELETE FROM dialogue_ngram_segment WHERE episode_id = ?", (ref,))
                segments = source.execute(
                    "SELECT segment_key, normalized FROM dialogue_segment WHERE episode_id = ?", (ref,),
                )
                for segment in segments:
                    db.execute("""
                        INSERT INTO dialogue_ngram_segment (segment_key, episode_id, normalized)
                        VALUES (?, ?, ?)
                        """, (segment["segment_key"], ref, segment["normalized"]))
                count += 1
        return count

    @staticmethod
    def candidates(db, tokens, job_id, *, lexical_version=None):
        # Each quoted term is a three-character phrase even when the server indexes bigrams.
        expression = " ".join(f'"{token}"' for token in tokens)
        return [row["segment_key"] for row in db.execute("""
            SELECT segment_key, MATCH(normalized) AGAINST (? IN BOOLEAN MODE) AS relevance
            FROM dialogue_ngram_segment s
            JOIN dialogue_ngram_episode i ON i.episode_id = s.episode_id
            WHERE MATCH(normalized) AGAINST (? IN BOOLEAN MODE) AND s.episode_id != ?
                AND (? IS NULL OR i.version = ? OR i.version LIKE ?)
            ORDER BY relevance DESC, segment_key LIMIT 48
            """, (expression, expression, job_id, lexical_version, lexical_version,
                   lexical_version + ":%" if lexical_version is not None else None))]
