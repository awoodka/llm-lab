CREATE TABLE IF NOT EXISTS chats (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

-- AUTOINCREMENT: an answer that ends after its chat was deleted must never find its row's id in use again.
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
  message_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS messages_of_chat ON messages (chat_id);
