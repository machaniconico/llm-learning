export const pathFor = (path = "") =>
  import.meta.env.BASE_URL.replace(/\/?$/, "/") + path;
export const lesson = pathFor("learn/m3-attention");
