import loadModel from "../shared/index.js";

export default function loadMathChat(options = {}) {
  return loadModel({ ...options, assetsURL: new URL("./", import.meta.url) });
}
