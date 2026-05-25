import type { AssistantMessage, Model, ToolResultMessage } from "@earendil-works/pi-ai";
import { Type } from "typebox";
import { describe, expect, it } from "vitest";
import { buildOpenAIResponsesParams, testing } from "./openai-transport-stream.js";

function buildModel(): Model<"openai-responses"> {
  return {
    id: "gpt-5.4",
    name: "gpt-5.4",
    api: "openai-responses",
    provider: "openai",
    baseUrl: "https://api.openai.com/v1",
    reasoning: true,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 128_000,
    maxTokens: 4096,
  };
}

function extractInput(payload: Record<string, unknown> | undefined) {
  return Array.isArray(payload?.input) ? payload.input : [];
}

function extractInputTypes(input: unknown[]) {
  return input
    .map((item) =>
      item && typeof item === "object" ? (item as Record<string, unknown>).type : undefined,
    )
    .filter((t): t is string => typeof t === "string");
}

function extractInputMessages(input: unknown[]) {
  return input.filter(
    (item): item is Record<string, unknown> =>
      !!item && typeof item === "object" && (item as Record<string, unknown>).type === "message",
  );
}

const ZERO_USAGE = {
  input: 0,
  output: 0,
  cacheRead: 0,
  cacheWrite: 0,
  totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
} as const;

type OpenAIResponsesOutput = Parameters<typeof testing.processResponsesStream>[1];

async function* streamChunks(chunks: readonly unknown[]): AsyncGenerator<never> {
  for (const chunk of chunks) {
    yield chunk as never;
  }
}

function buildReasoningPart(
  params: {
    id?: string;
    encryptedContent?: string;
    metadata?: unknown;
  } = {},
) {
  const replayItem = {
    type: "reasoning",
    id: params.id ?? "rs_test",
    summary: [],
    ...(params.encryptedContent ? { encrypted_content: params.encryptedContent } : {}),
  };
  return {
    type: "thinking" as const,
    thinking: "internal",
    thinkingSignature: JSON.stringify(replayItem),
    ...(params.metadata ? { openclawReasoningReplay: params.metadata } : {}),
  };
}

function buildAssistantMessage(params: {
  stopReason: AssistantMessage["stopReason"];
  content: AssistantMessage["content"];
}): AssistantMessage {
  return {
    role: "assistant",
    api: "openai-responses",
    provider: "openai",
    model: "gpt-5.4",
    usage: ZERO_USAGE,
    stopReason: params.stopReason,
    timestamp: Date.now(),
    content: params.content,
  };
}

function buildOpenAIResponsesInput(params: {
  messages: Array<
    AssistantMessage | ToolResultMessage | { role: "user"; content: string; timestamp: number }
  >;
  tools?: Array<{
    name: string;
    description: string;
    parameters: ReturnType<typeof Type.Object>;
  }>;
  options?: Record<string, unknown>;
}) {
  const payload = buildOpenAIResponsesParams(
    buildModel(),
    {
      systemPrompt: "system",
      messages: params.messages,
      ...(params.tools ? { tools: params.tools } : {}),
    },
    params.options as never,
  );
  const input = extractInput(payload);
  return {
    input,
    types: extractInputTypes(input),
  };
}

describe("openai-responses reasoning replay", () => {
  it("does not replay bare reasoning ids for stateless tool continuations", async () => {
    const assistantToolOnly = buildAssistantMessage({
      stopReason: "toolUse",
      content: [
        buildReasoningPart({ id: "rs_non_persisted" }),
        {
          type: "toolCall",
          id: "call_123|fc_123",
          name: "noop",
          arguments: {},
        },
      ],
    });

    const toolResult: ToolResultMessage = {
      role: "toolResult",
      toolCallId: "call_123|fc_123",
      toolName: "noop",
      content: [{ type: "text", text: "ok" }],
      isError: false,
      timestamp: Date.now(),
    };

    const { input, types } = buildOpenAIResponsesInput({
      messages: [
        {
          role: "user",
          content: "Call noop.",
          timestamp: Date.now(),
        },
        assistantToolOnly,
        toolResult,
        {
          role: "user",
          content: "Now reply with ok.",
          timestamp: Date.now(),
        },
      ],
      tools: [
        {
          name: "noop",
          description: "no-op",
          parameters: Type.Object({}, { additionalProperties: false }),
        },
      ],
    });

    expect(types).not.toContain("reasoning");
    expect(types).toContain("function_call");

    const functionCall = input.find(
      (item) =>
        item &&
        typeof item === "object" &&
        (item as Record<string, unknown>).type === "function_call",
    ) as Record<string, unknown> | undefined;
    expect(functionCall?.call_id).toBe("call_123");
    expect(functionCall?.id).toBe("fc_123");
  });

  it("strips bare reasoning items recursively before Responses transport", () => {
    const request = {
      input: [
        {
          type: "message",
          role: "user",
          content: [
            { type: "input_text", text: "continue" },
            { type: "reasoning", id: "rs_nested", summary: [] },
          ],
        },
        { type: "reasoning", id: "rs_top", summary: [] },
        {
          type: "reasoning",
          id: "rs_encrypted",
          encrypted_content: "ciphertext",
          summary: [],
        },
      ],
    };

    const stripped = testing.stripBareResponsesReasoningInput(request as never);
    const input = extractInput(stripped.request as Record<string, unknown>);
    const message = input.find(
      (item) =>
        item && typeof item === "object" && (item as Record<string, unknown>).type === "message",
    ) as Record<string, unknown> | undefined;
    const content = Array.isArray(message?.content) ? message.content : [];

    expect(stripped.stripped).toBe(true);
    expect(input).not.toContainEqual(expect.objectContaining({ id: "rs_top" }));
    expect(input).toContainEqual(expect.objectContaining({ id: "rs_encrypted" }));
    expect(content).not.toContainEqual(expect.objectContaining({ id: "rs_nested" }));
  });

  it("replays encrypted reasoning when provenance matches", async () => {
    const model = buildModel();
    const metadata = testing.buildOpenAIResponsesReasoningReplayMetadata(model, {
      authProfileId: "openai:test",
      sessionId: "session-123",
    });
    const assistantWithText = buildAssistantMessage({
      stopReason: "stop",
      content: [
        buildReasoningPart({
          id: "rs_encrypted",
          encryptedContent: "ciphertext",
          metadata,
        }),
        { type: "text", text: "hello", textSignature: "msg_test" },
      ],
    });

    const { input, types } = buildOpenAIResponsesInput({
      messages: [
        { role: "user", content: "Hi", timestamp: Date.now() },
        assistantWithText,
        { role: "user", content: "Ok", timestamp: Date.now() },
      ],
      options: {
        authProfileId: "openai:test",
        sessionId: "session-123",
        extraParams: { responsesIncludeEncryptedReasoningContent: true },
      },
    });

    expect(types).toContain("reasoning");
    expect(types).toContain("message");
    const reasoningItem = input.find(
      (item) =>
        item && typeof item === "object" && (item as Record<string, unknown>).type === "reasoning",
    ) as Record<string, unknown> | undefined;
    expect(reasoningItem).toMatchObject({
      type: "reasoning",
      id: "rs_encrypted",
      encrypted_content: "ciphertext",
    });
  });

  it("backfills encrypted reasoning from completed output before replay", async () => {
    const model = buildModel();
    const output: OpenAIResponsesOutput = {
      role: "assistant" as const,
      content: [],
      api: model.api,
      provider: model.provider,
      model: model.id,
      usage: { ...ZERO_USAGE },
      stopReason: "stop",
      timestamp: Date.now(),
    };

    await testing.processResponsesStream(
      streamChunks([
        { type: "response.output_item.added", item: { type: "reasoning" } },
        {
          type: "response.output_item.done",
          item: {
            type: "reasoning",
            id: "rs_completed_only",
            summary: [{ type: "summary_text", text: "Need a tool." }],
          },
        },
        {
          type: "response.completed",
          response: {
            id: "resp_completed_only",
            status: "completed",
            output: [
              {
                type: "reasoning",
                id: "rs_completed_only",
                encrypted_content: "completed-ciphertext",
                summary: [{ type: "summary_text", text: "Need a tool." }],
              },
            ],
          },
        },
      ]),
      output,
      { push() {} },
      model,
      { authProfileId: "openai:test", sessionId: "session-123" },
    );

    const expectedReplayMetadata = testing.buildOpenAIResponsesReasoningReplayMetadata(model, {
      authProfileId: "openai:test",
      sessionId: "session-123",
    });
    const thinkingBlock = output.content[0] as {
      thinkingSignature?: string;
      openclawReasoningReplay?: unknown;
    };
    const replayItem = JSON.parse(thinkingBlock.thinkingSignature ?? "{}") as Record<
      string,
      unknown
    >;

    expect(replayItem).toMatchObject({
      type: "reasoning",
      id: "rs_completed_only",
      encrypted_content: "completed-ciphertext",
    });
    expect(thinkingBlock.openclawReasoningReplay).toEqual(expectedReplayMetadata);

    const assistantWithTool = buildAssistantMessage({
      stopReason: "toolUse",
      content: [
        thinkingBlock as AssistantMessage["content"][number],
        { type: "toolCall", id: "call_123|fc_123", name: "noop", arguments: {} },
      ],
    });
    const toolResult: ToolResultMessage = {
      role: "toolResult",
      toolCallId: "call_123|fc_123",
      toolName: "noop",
      content: [{ type: "text", text: "ok" }],
      isError: false,
      timestamp: Date.now(),
    };
    const { input } = buildOpenAIResponsesInput({
      messages: [
        { role: "user", content: "Call noop.", timestamp: Date.now() },
        assistantWithTool,
        toolResult,
      ],
      tools: [
        {
          name: "noop",
          description: "no-op",
          parameters: Type.Object({}, { additionalProperties: false }),
        },
      ],
      options: {
        authProfileId: "openai:test",
        sessionId: "session-123",
        extraParams: { responsesIncludeEncryptedReasoningContent: true },
      },
    });

    expect(
      input.find((item) => (item as Record<string, unknown>).type === "reasoning"),
    ).toMatchObject({
      type: "reasoning",
      id: "rs_completed_only",
      encrypted_content: "completed-ciphertext",
    });
  });

  it.each(["commentary", "final_answer"] as const)(
    "replays assistant message phase metadata for %s",
    async (phase) => {
      const assistantWithText = buildAssistantMessage({
        stopReason: "stop",
        content: [
          buildReasoningPart({ encryptedContent: "ciphertext" }),
          {
            type: "text",
            text: "hello",
            textSignature: JSON.stringify({ v: 1, id: `msg_${phase}`, phase }),
          },
        ],
      });

      const { input, types } = buildOpenAIResponsesInput({
        messages: [
          { role: "user", content: "Hi", timestamp: Date.now() },
          assistantWithText,
          { role: "user", content: "Ok", timestamp: Date.now() },
        ],
      });

      expect(types).toContain("message");

      const replayedMessage = extractInputMessages(input).find(
        (item) => item.id === `msg_${phase}`,
      );
      expect(replayedMessage?.phase).toBe(phase);
    },
  );
});
