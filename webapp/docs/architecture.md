# How the web app is built

React components use the types in `src/contracts/`. They do not know which server they talk to. One adapter in `src/adapters/` turns the server's answers into those types.

```text
React components  ->  StartBackend (src/contracts/backend.ts)  ->  one adapter
                                                                   demo:   made-up data, no server
                                                                   public: the Python service in src/start/web
```

The demo adapter is for looking at the screens. Its data is labelled as a demo and is not a result.

## Rules the interface follows

- It never calculates a result. Numbers come from stored records.
- If the server does not send a percentage, the interface shows a stage, not an invented percentage.
- Findings and record ids come from the server.
- What a person or an agent does becomes part of the run history.

## Events

A run sends ordered events. Each has `eventId`, `sequence`, `runId`, `timestamp` and `type`, and may name a `nodeId` and `parentNodeId`. The page can rebuild its state from them.

## Questions about a run

A question goes to the server, which may ask a language model if a key is set there. The answer must cite record ids. The server checks each id and fills in the numbers itself. In demo mode the replies are scripted.

`src/adapters/public/WebLLMReviewer.ts` can run a small model inside the browser. The page does not use it at the moment.

## Use another server

1. Write a class that implements `StartBackend` in `src/adapters/`.
2. Check each answer with the functions in `src/contracts/validators.ts`.
3. Create your adapter in `src/app/App.tsx`, where the two existing ones are chosen.

The components do not need a change.
