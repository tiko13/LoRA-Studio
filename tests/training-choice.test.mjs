import assert from "node:assert/strict";
import test from "node:test";
import { coordinateGeneration, verifyTrainingAdmission } from "../integrations/promptstudio/training-choice.js";

for (const mode of ["pause", "queue", null]) {
  test(`training choice ${mode ?? "cancel"}`, async () => {
    const calls = [];
    const fetchApi = async (path, options) => {
      const action = path.split("/").pop();
      const data = options.body && JSON.parse(options.body);
      calls.push(action);
      if (action === "begin") assert.equal(data.mode, mode);
      return Response.json(action === "training" ? {job: "synthetic", can_pause: true} : {ready: action === "pulse"});
    };
    const ask = () => ({choice: Promise.resolve(mode), waiting() {}, close() {}, cancelled: () => false});
    const result = await coordinateGeneration(fetchApi, {querySelector: () => null},
      () => { calls.push("generate"); return true; }, assert.fail, {ask, wait: async () => {}});
    assert.equal(result, Boolean(mode));
    assert.deepEqual(calls, mode ? ["training", "begin", "pulse", "generate", "finish"] : ["training"]);
  });
}

test("a failed submission releases its pause and preserves the generation error", async () => {
  const calls = [];
  const fetchApi = async path => {
    calls.push(path.split("/").pop());
    return Response.json({job: "synthetic", ready: true});
  };
  await assert.rejects(coordinateGeneration(fetchApi, {querySelector: () => null},
    () => { throw Error("generation failed"); }, assert.fail,
    {ask: () => ({choice: "pause", waiting() {}, close() {}, cancelled: () => false})}), /generation failed/);
  assert.deepEqual(calls, ["training", "begin", "finish"]);
});

test("a suspended tab cannot submit using an expired pause", async () => {
  const fetchApi = async path => path.endsWith("/pulse")
    ? Response.json({error: "Pause expired"}, {status: 409})
    : Response.json({job: "synthetic", ready: true});
  const run = () => verifyTrainingAdmission(fetchApi);
  await assert.rejects(coordinateGeneration(fetchApi, {querySelector: () => null}, run, assert.fail,
    {ask: () => ({choice: "pause", waiting() {}, close() {}, cancelled: () => false})}), /Pause expired/);
});

test("a background edit cannot replace the inputs of a waiting request", async () => {
  let version = 1;
  const notices = [];
  const fetchApi = async path => Response.json({job: "synthetic", ready: path.endsWith("/pulse")});
  const result = await coordinateGeneration(fetchApi, {querySelector: () => null}, assert.fail,
    message => notices.push(message), {fingerprint: () => version, wait: () => { version++; },
      ask: () => ({choice: "queue", waiting() {}, close() {}, cancelled: () => false})});
  assert.equal(result, false);
  assert.match(notices[0], /inputs changed/);
});
