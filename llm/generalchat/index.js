import loadModel from "../shared/index.js";

export default function loadGeneralChat(options = {}) {
  return loadModel({ ...options, assetsURL: new URL("./", import.meta.url) });
}
