// Vite's `?raw` suffix imports a file's text (used by tests that read a
// server template; see lib/activity-toast.test.ts).
declare module "*?raw" {
  const text: string;
  export default text;
}
