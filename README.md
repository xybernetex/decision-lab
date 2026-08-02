# Xybernetex MDP Lab

An AI-assisted Markov Decision Process laboratory built around a deterministic
MDP engine. The Llama adapter drafts structured scenarios, while the solver
owns policy computation.

## What It Does

- Edit an MDP model with states, actions, transition probabilities, and rewards.
- Visualize the selected action as a state graph.
- Run deterministic value iteration in real time.
- Inspect state values, Q-values, Bellman error, and policy explanations.
- Load reusable scenarios such as wildfire management and medieval governance.
- Draft new MDP JSON through Cloudflare Workers AI when credentials are set.

## Architecture

The project follows the DBTS idea from the brief: one canonical spine object,
`MDPModel`, flows through the app.

- `app/lib/mdp.ts`: model types, validation, value iteration, explanations, and presets.
- `app/page.tsx`: interactive lab UI.
- `app/api/llama/route.ts`: Cloudflare Llama adapter boundary.

The solver never calls the LLM. The LLM never computes the optimal policy.

## Cloudflare Llama Setup

Set these environment variables to enable live scenario generation:

```bash
CLOUDFLARE_ACCOUNT_ID=your_account_id
CLOUDFLARE_API_TOKEN=your_workers_ai_token
CLOUDFLARE_AI_MODEL=@cf/meta/llama-3.1-8b-instruct
```

Without credentials, the adapter returns a local structured draft so the UI
remains usable.

## Commands

```bash
npm run dev
npm run build
npm test
```
