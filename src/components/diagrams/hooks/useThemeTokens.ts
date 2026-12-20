import { useSyncExternalStore } from "react";

function subscribe(refresh: () => void) {
  const observer = new MutationObserver(refresh);
  observer.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme"],
  });
  return () => observer.disconnect();
}

// Canvas effects read the computed tokens again whenever this snapshot changes.
export function useThemeTokens() {
  return useSyncExternalStore(
    subscribe,
    () => document.documentElement.dataset.theme,
    () => "light",
  );
}
