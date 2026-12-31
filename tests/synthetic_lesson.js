// UI-only scores. Original 2.0 samples remain unchanged for read-only tests.
module.exports = function syntheticLesson(name) {
  const data = structuredClone(require("./fixtures/scores/"+name+".json"));
  data.model = "satori-3.1";
  // Exercise rule-based explanations. These samples have no native outcome evidence.
  for (const o of data.satori_options) {
    delete o.components;
    Object.assign(o,{relative_pt:(o.q-data.satori_options[0].q)/17.76328491467708,action_id:o.action_idx*20});
  }
  return data;
};
