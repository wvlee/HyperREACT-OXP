// Scores a grid of inputs with each exported model, using the same tree
// walker as the standalone page. Reads web/model.json, writes CSV to stdout.
"use strict";

const fs = require("fs");
const path = require("path");

const MODELS = JSON.parse(
  fs.readFileSync(path.join(__dirname, "..", "web", "model.json"), "utf8")
);

function treeMargin(tree, row) {
  let node = 0;
  while (tree.feature[node] >= 0) {
    const value = row[tree.feature[node]];
    if (value === null || Number.isNaN(value)) {
      node = tree.missing[node];
    } else {
      node = value < tree.threshold[node] ? tree.left[node] : tree.right[node];
    }
  }
  return tree.leaf[node];
}

function predictProbability(name, row) {
  const model = MODELS[name];
  let margin = model.base_margin;
  for (const tree of model.trees) margin += treeMargin(tree, row);
  const raw = 1 / (1 + Math.exp(-margin));
  return 1 / (1 + Math.exp(model.calibration.a * raw + model.calibration.b));
}

const cycles = [];
for (let c = 3; c <= 20; c++) cycles.push(c);
const intervals = [7, 10, 13, 14, 15, 17, 18, 19, 21, 24, 28, 35, 42, 56];
const thirds = {
  // absolute basophil count, cells/uL
  absolute: [0, 1, 2.5, 5, 9.9, 10, 10.1, 15, 20, 30, 50, 100, 250, 300],
  // change in absolute basophil count, cells/uL
  change: [-120, -50, -20, -10, -1, -0.1, 0, 0.1, 1, 5, 10, 25, 60, 150]
};

const lines = ["model,n_chemo,delta,third,probability"];
for (const name of Object.keys(MODELS)) {
  for (const c of cycles) {
    for (const d of intervals) {
      for (const t of thirds[name]) {
        lines.push([name, c, d, t, predictProbability(name, [c, d, t]).toFixed(12)].join(","));
      }
    }
  }
}
process.stdout.write(lines.join("\n") + "\n");
