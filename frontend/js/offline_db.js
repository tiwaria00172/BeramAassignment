/**
 * IndexedDB offline report queue for BeRAM PWA.
 * Stores binary image Blobs, GPS metadata, client idempotency IDs, and sync state.
 */

const DB_NAME = "beram_offline_db";
const DB_VERSION = 1;
const STORE_NAME = "offline_reports";

function openDb() {
  return new Promise((resolve, reject) => {
    if (!window.indexedDB) {
      reject(new Error("IndexedDB is unavailable in this browser."));
      return;
    }
    const req = window.indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: "client_report_id" });
        store.createIndex("sync_status", "sync_status", { unique: false });
        store.createIndex("created_at", "created_at", { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export function generateClientReportId() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    return `offline-${window.crypto.randomUUID()}`;
  }
  return `offline-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export async function saveOfflineReport(record) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).put(record);
    tx.oncomplete = () => resolve(record);
    tx.onerror = () => reject(tx.error);
  });
}

export async function listOfflineReports() {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const req = tx.objectStore(STORE_NAME).getAll();
    req.onsuccess = () => {
      const items = req.result || [];
      items.sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
      resolve(items);
    };
    req.onerror = () => reject(req.error);
  });
}

export async function updateOfflineReport(clientReportId, patch) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const getReq = store.get(clientReportId);
    getReq.onsuccess = () => {
      const existing = getReq.result;
      if (!existing) {
        resolve(null);
        return;
      }
      const updated = { ...existing, ...patch };
      store.put(updated);
      tx.oncomplete = () => resolve(updated);
    };
    getReq.onerror = () => reject(getReq.error);
    tx.onerror = () => reject(tx.error);
  });
}

export async function clearSyncedOfflineReports() {
  const items = await listOfflineReports();
  const syncedIds = items.filter((i) => i.sync_status === "synced").map((i) => i.client_report_id);
  if (!syncedIds.length) return 0;

  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    syncedIds.forEach((id) => store.delete(id));
    tx.oncomplete = () => resolve(syncedIds.length);
    tx.onerror = () => reject(tx.error);
  });
}
