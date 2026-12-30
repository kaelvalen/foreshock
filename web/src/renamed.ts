// Foreshock was Weightsmith until 0.1.1: carry this browser's settings and unsaved project over once.
// Imported first in main.tsx, because the store reads them as it loads.
try {
  for (const key of Object.keys(localStorage)) {
    if (!key.startsWith("weightsmith.")) continue;
    const now = key.replace("weightsmith.", "foreshock.");
    if (localStorage.getItem(now) === null) localStorage.setItem(now, localStorage.getItem(key)!);
    localStorage.removeItem(key);
  }
} catch {
  /* storage unavailable */
}
