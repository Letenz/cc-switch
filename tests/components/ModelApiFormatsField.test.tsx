import { useState } from "react";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import i18n from "i18next";
import zh from "@/i18n/locales/zh.json";
import {
  ModelApiFormatsField,
  buildModelApiFormats,
  modelApiFormatRows,
} from "@/components/providers/forms/ModelApiFormatsField";

function Harness({ isFullUrl = false }: { isFullUrl?: boolean }) {
  const [unlimited, setUnlimited] = useState(false);
  const [rows, setRows] = useState(() =>
    modelApiFormatRows({ "chat-model": "openai_chat" }),
  );
  return (
    <>
      <ModelApiFormatsField
        rows={rows}
        onChange={setRows}
        defaultFormat="openai_responses"
        models={["chat-model", "messages-model"]}
        isFullUrl={isFullUrl}
        onAutomaticChange={() => {}}
        unlimitedGeminiRetries={unlimited}
        onUnlimitedGeminiRetriesChange={setUnlimited}
      />
      <output data-testid="saved-formats">
        {JSON.stringify(buildModelApiFormats(rows).formats ?? {})}
      </output>
    </>
  );
}

describe("model API format overrides", () => {
  beforeEach(() => {
    HTMLElement.prototype.scrollIntoView = vi.fn();
    i18n.addResourceBundle(
      "zh",
      "translation",
      {
        modelApiFormats: zh.modelApiFormats,
      },
      true,
      true,
    );
  });

  it("normalizes the upstream model ID and omits inherited formats", () => {
    const rows = modelApiFormatRows({
      " chat-model[1M] ": "openai_chat",
      "native-model": "inherit",
      "future-model": "future_protocol",
    });
    expect(buildModelApiFormats(rows)).toEqual({
      formats: {
        "chat-model": "openai_chat",
        "future-model": "future_protocol",
      },
    });
    expect(buildModelApiFormats([]).formats).toBeUndefined();
  });

  it("explains automatic protocol selection and Gemini rate limit retries", () => {
    render(<Harness />);
    expect(
      screen.getByRole("switch", { name: "按模型名自动选择协议" }),
    ).toBeInTheDocument();
    expect(screen.getByText(/gemini 开头/)).toHaveTextContent(
      "流式 Chat Completions",
    );
    expect(screen.getByText(/Google Gemini 上游返回 429/)).toHaveTextContent(
      "每隔 2 秒",
    );
  });

  it("enables unlimited Gemini retries and restores the five-retry default when disabled", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    const toggle = screen.getByRole("switch", { name: "Gemini 429 无限重试" });
    expect(toggle).not.toBeChecked();
    await user.click(toggle);
    expect(toggle).toBeChecked();
    expect(screen.getByText(/为自动化任务持续重试/)).toHaveTextContent(
      "不限制次数",
    );
    expect(screen.queryByText(/最多重试 5 次/)).toBeNull();
    await user.click(toggle);
    expect(screen.getByText(/Google Gemini 上游返回 429/)).toHaveTextContent(
      "最多重试 5 次",
    );
  });

  it("rejects missing IDs and duplicate normalized IDs", () => {
    expect(
      buildModelApiFormats(modelApiFormatRows({ " ": "anthropic" })).error,
    ).toBe("modelRequired");
    expect(
      buildModelApiFormats(
        modelApiFormatRows({
          "model[1m]": "anthropic",
          model: "openai_chat",
        }),
      ).error,
    ).toBe("duplicateModel");
  });

  it("restores inheritance and lets the user remove the model override", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    await user.click(
      screen.getByRole("combobox", { name: "第 1 个模型 API 协议" }),
    );
    await user.click(
      screen.getByRole("option", { name: "继承：OpenAI Responses" }),
    );
    expect(screen.getByTestId("saved-formats")).toHaveTextContent("{}");
    await user.click(screen.getByRole("button", { name: "删除第 1 个模型" }));
    expect(
      screen.queryByRole("combobox", { name: "第 1 个模型 API 协议" }),
    ).toBeNull();
  });

  it("allows adding a model and selecting its independent protocol", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    await user.click(screen.getByRole("button", { name: "添加模型" }));
    await user.type(
      screen.getByRole("combobox", { name: "第 2 个模型 ID" }),
      "messages-model",
    );
    await user.click(
      screen.getByRole("combobox", { name: "第 2 个模型 API 协议" }),
    );
    await user.click(
      screen.getByRole("option", { name: "Anthropic Messages" }),
    );
    expect(screen.getByTestId("saved-formats")).toHaveTextContent(
      '"messages-model":"anthropic"',
    );
  });

  it("explains the full URL conflict while allowing stale overrides to be removed", async () => {
    const user = userEvent.setup();
    render(<Harness isFullUrl />);
    expect(screen.getByRole("alert")).toHaveTextContent("完整端点 URL");
    expect(screen.getByRole("button", { name: "添加模型" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "删除第 1 个模型" }));
    expect(screen.getByTestId("saved-formats")).toHaveTextContent("{}");
  });
});
