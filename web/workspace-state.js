// Navigation metadata only. Project and image drafts keep their existing revision checks.
export function workspaceState(storage) {
  const cache = new Map();
  const key = id => 'lora-studio.view.' + id;
  function read(id) {
    if (!cache.has(id)) {
      let value;
      try { value = JSON.parse(storage.getItem(key(id))); } catch {}
      cache.set(id, value && typeof value === 'object' ? value : {});
    }
    return cache.get(id);
  }
  function write(id, patch) {
    const value = {...read(id), ...patch};
    cache.set(id, value);
    try { storage.setItem(key(id), JSON.stringify(value)); } catch {}
    return value;
  }
  return {read, write, remove(id) {cache.delete(id);try {storage.removeItem(key(id));} catch {}}};
}
