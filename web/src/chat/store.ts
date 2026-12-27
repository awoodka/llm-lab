import { openFile, tx, type Db } from '../db.ts';

export type Question = { role: 'user'; text: string };
export type Answer = {
  role: 'assistant';
  text: string;
  thinking: string;
  /** The model's name at the time. */
  model: string;
  /** From the first thinking to the first text. */
  seconds: number | null;
  tokens: number | null;
  tps: number | null;
  /** `full`: the chat no longer fits the model's context. */
  end: 'done' | 'stopped' | 'lost' | 'full';
};
export type Message = Question | Answer;
export type Chat = { id: string; title: string; updated_at: string; messages: Message[] };

export const openChats = (path = process.env.DB_PATH ?? 'data/chat.db') => openFile(path, new URL('./schema.sql', import.meta.url));

export const getChats = (db: Db) => db.prepare('SELECT id, title, updated_at FROM chats ORDER BY updated_at DESC').all();

export function getChat(db: Db, id: string): Chat | null {
  const chat = db.prepare('SELECT id, title, updated_at FROM chats WHERE id = ?').get(id);
  if (!chat) return null;
  const messages = db.prepare('SELECT message_json FROM messages WHERE chat_id = ? ORDER BY id').all(id);
  return { ...chat, messages: messages.map((m) => JSON.parse(String(m.message_json))) } as Chat;
}

export const addChat = (db: Db, id: string, title: string) => db.prepare("INSERT INTO chats (id, title, updated_at) VALUES (?, ?, '')").run(id, title);

export const deleteChat = (db: Db, id: string) => db.prepare('DELETE FROM chats WHERE id = ?').run(id);

/** Adds a question and its answer. Without a question, the answer takes the place of the last one. Returns the answer's row. */
export function addTurn(db: Db, chatId: string, question: string | null, answer: Answer): number {
  const add = (m: Message) => Number(db.prepare('INSERT INTO messages (chat_id, message_json) VALUES (?, ?)').run(chatId, JSON.stringify(m)).lastInsertRowid);
  return tx(db, () => {
    if (question === null) db.prepare('DELETE FROM messages WHERE id = (SELECT max(id) FROM messages WHERE chat_id = ?)').run(chatId);
    else add({ role: 'user', text: question });
    db.prepare('UPDATE chats SET updated_at = ? WHERE id = ?').run(new Date().toISOString(), chatId);
    return add(answer);
  });
}

export const saveAnswer = (db: Db, row: number, answer: Answer) => db.prepare('UPDATE messages SET message_json = ? WHERE id = ?').run(JSON.stringify(answer), row);
