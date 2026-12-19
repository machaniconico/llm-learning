import { handleSimulationRequest } from "./simulation-core";
self.onmessage = ({ data }) => {
  const { delay = 0, ...req } = data;
  const result = handleSimulationRequest(req);
  setTimeout(() => self.postMessage(result), delay);
};
