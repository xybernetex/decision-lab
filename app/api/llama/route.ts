import { NextRequest, NextResponse } from "next/server";
import { validateMDP, type MDPModel } from "../../lib/mdp";

const fallback: MDPModel = {
  id: "llama-draft",
  title: "Llama Draft Scenario",
  discount: 0.9,
  states: [
    { id: "stable", label: "Stable", x: 130, y: 130 },
    { id: "strained", label: "Strained", x: 370, y: 95 },
    { id: "crisis", label: "Crisis", x: 370, y: 230 },
    { id: "repaired", label: "Repaired", x: 600, y: 155 },
  ],
  actions: [
    { id: "observe", label: "Observe" },
    { id: "intervene", label: "Intervene" },
  ],
  transitions: [
    { from: "stable", action: "observe", to: "stable", probability: 0.75, reward: 4 },
    { from: "stable", action: "observe", to: "strained", probability: 0.25, reward: 0 },
    { from: "stable", action: "intervene", to: "repaired", probability: 1, reward: 2 },
    { from: "strained", action: "observe", to: "crisis", probability: 0.55, reward: -6 },
    { from: "strained", action: "observe", to: "strained", probability: 0.45, reward: -2 },
    { from: "strained", action: "intervene", to: "repaired", probability: 0.7, reward: 3 },
    { from: "strained", action: "intervene", to: "strained", probability: 0.3, reward: -1 },
    { from: "crisis", action: "observe", to: "crisis", probability: 0.8, reward: -9 },
    { from: "crisis", action: "observe", to: "strained", probability: 0.2, reward: -4 },
    { from: "crisis", action: "intervene", to: "repaired", probability: 0.55, reward: 1 },
    { from: "crisis", action: "intervene", to: "crisis", probability: 0.45, reward: -5 },
    { from: "repaired", action: "observe", to: "stable", probability: 0.65, reward: 5 },
    { from: "repaired", action: "observe", to: "repaired", probability: 0.35, reward: 2 },
    { from: "repaired", action: "intervene", to: "stable", probability: 0.8, reward: 4 },
    { from: "repaired", action: "intervene", to: "repaired", probability: 0.2, reward: 1 },
  ],
};

function systemPrompt(userPrompt: string) {
  return `Create a compact Markov Decision Process as JSON only. The schema is:
{"id":"slug","title":"Name","discount":0.9,"states":[{"id":"slug","label":"Name","x":120,"y":130}],"actions":[{"id":"slug","label":"Name"}],"transitions":[{"from":"state_id","action":"action_id","to":"state_id","probability":0.7,"reward":3}]}
Rules: 3 to 6 states, 2 to 4 actions, numeric rewards, discount between 0 and 1, and probabilities for every state-action pair must sum to 1.
User request: ${userPrompt}`;
}

function extractJson(text: string) {
  const start = text.indexOf("{");
  const end = text.lastIndexOf("}");
  if (start === -1 || end === -1 || end <= start) {
    throw new Error("The model did not return JSON.");
  }
  return JSON.parse(text.slice(start, end + 1)) as MDPModel;
}

export async function POST(request: NextRequest) {
  const { prompt } = (await request.json()) as { prompt?: string };
  const accountId = process.env.CLOUDFLARE_ACCOUNT_ID;
  const token = process.env.CLOUDFLARE_API_TOKEN;
  const model = process.env.CLOUDFLARE_AI_MODEL ?? "@cf/meta/llama-3.1-8b-instruct";

  if (!prompt?.trim()) {
    return NextResponse.json({ error: "Prompt is required." }, { status: 400 });
  }

  if (!accountId || !token) {
    return NextResponse.json({
      model: fallback,
      note: "Cloudflare credentials are not configured, so a local draft scenario was returned.",
    });
  }

  const response = await fetch(
    `https://api.cloudflare.com/client/v4/accounts/${accountId}/ai/run/${model}`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        messages: [
          { role: "system", content: "You return valid JSON only." },
          { role: "user", content: systemPrompt(prompt) },
        ],
      }),
    },
  );

  if (!response.ok) {
    return NextResponse.json({ error: "Cloudflare Workers AI request failed." }, { status: 502 });
  }

  const data = await response.json();
  const text = data.result?.response ?? data.result?.text ?? "";
  const modelJson = extractJson(text);
  const issues = validateMDP(modelJson);
  const hasErrors = issues.some((issue) => issue.severity === "error");

  if (hasErrors) {
    return NextResponse.json({ error: "Generated MDP failed validation.", issues }, { status: 422 });
  }

  return NextResponse.json({ model: modelJson, issues });
}
