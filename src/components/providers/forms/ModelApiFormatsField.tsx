import { useTranslation } from "react-i18next";
import { Plus, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { ModelApiFormat } from "@/types";

export interface ModelApiFormatRow {
  id: string;
  model: string;
  format: string;
}

const FORMATS: Record<ModelApiFormat, string> = {
  openai_responses: "OpenAI Responses",
  openai_chat: "OpenAI Chat Completions",
  anthropic: "Anthropic Messages",
  gemini_native: "Google Gemini Native",
};

export function modelApiFormatRows(
  formats: Record<string, string> | undefined,
): ModelApiFormatRow[] {
  return Object.entries(formats ?? {}).map(([model, format]) => ({
    id: crypto.randomUUID(),
    model,
    format,
  }));
}

function modelId(model: string) {
  return model
    .trim()
    .replace(/\[1m\]$/i, "")
    .trim();
}

export function buildModelApiFormats(rows: ModelApiFormatRow[]): {
  formats: Record<string, string> | undefined;
  error?: "modelRequired" | "duplicateModel";
} {
  const entries: [string, string][] = [];
  const seen = new Set<string>();
  for (const row of rows) {
    const model = modelId(row.model);
    if (!model) return { formats: undefined, error: "modelRequired" };
    if (seen.has(model)) return { formats: undefined, error: "duplicateModel" };
    seen.add(model);
    if (row.format !== "inherit") entries.push([model, row.format]);
  }
  return { formats: entries.length ? Object.fromEntries(entries) : undefined };
}

export function ModelApiFormatsField({
  rows,
  onChange,
  defaultFormat,
  models,
  isFullUrl,
  automatic = false,
  onAutomaticChange,
  unlimitedGeminiRetries = false,
  onUnlimitedGeminiRetriesChange,
}: {
  rows: ModelApiFormatRow[];
  onChange: (rows: ModelApiFormatRow[]) => void;
  defaultFormat: string;
  models: string[];
  isFullUrl: boolean;
  automatic?: boolean;
  onAutomaticChange?: (automatic: boolean) => void;
  unlimitedGeminiRetries?: boolean;
  onUnlimitedGeminiRetriesChange?: (unlimited: boolean) => void;
}) {
  const { t } = useTranslation();
  const update = (id: string, change: Partial<ModelApiFormatRow>) =>
    onChange(rows.map((row) => (row.id === id ? { ...row, ...change } : row)));
  const error = buildModelApiFormats(rows).error;
  const defaultLabel = automatic
    ? t("modelApiFormats.autoLabel")
    : (FORMATS[defaultFormat as ModelApiFormat] ?? defaultFormat);

  return (
    <div className="space-y-3 rounded-lg border p-4">
      <div className="flex items-center justify-between gap-3">
        <Label>{t("modelApiFormats.title")}</Label>
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={isFullUrl}
          onClick={() =>
            onChange([
              ...rows,
              { id: crypto.randomUUID(), model: "", format: "inherit" },
            ])
          }
        >
          <Plus className="mr-1 h-3.5 w-3.5" />
          {t("modelApiFormats.addModel")}
        </Button>
      </div>
      <p className="text-xs text-muted-foreground">
        {t("modelApiFormats.help")}
      </p>
      {onAutomaticChange && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-3">
            <Label htmlFor="auto-model-api-format">
              {t("modelApiFormats.autoLabel")}
            </Label>
            <Switch
              id="auto-model-api-format"
              checked={automatic}
              disabled={isFullUrl && !automatic}
              onCheckedChange={onAutomaticChange}
            />
          </div>
          <p className="text-xs text-muted-foreground">
            {t("modelApiFormats.autoHelp")}
          </p>
        </div>
      )}
      {onUnlimitedGeminiRetriesChange && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-3">
            <Label htmlFor="gemini-429-unlimited-retries">
              {t("modelApiFormats.unlimitedRetryLabel")}
            </Label>
            <Switch
              id="gemini-429-unlimited-retries"
              checked={unlimitedGeminiRetries}
              onCheckedChange={onUnlimitedGeminiRetriesChange}
            />
          </div>
          <p className="text-xs text-muted-foreground">
            {t(
              unlimitedGeminiRetries
                ? "modelApiFormats.unlimitedRetryHelp"
                : "modelApiFormats.geminiRetryHelp",
            )}
          </p>
        </div>
      )}
      {isFullUrl && (
        <p className="text-xs text-destructive" role="alert">
          {t("modelApiFormats.fullUrlConflict")}
        </p>
      )}
      <datalist id="model-api-format-models">
        {[...new Set(models.map(modelId).filter(Boolean))].map((model) => (
          <option key={model} value={model} />
        ))}
      </datalist>
      {rows.map((row, index) => (
        <div key={row.id} className="flex items-center gap-2">
          <Input
            className="min-w-0 flex-1 font-mono"
            value={row.model}
            list="model-api-format-models"
            placeholder={t("modelApiFormats.modelId")}
            aria-label={t("modelApiFormats.modelLabel", { index: index + 1 })}
            disabled={isFullUrl}
            onChange={(event) => update(row.id, { model: event.target.value })}
          />
          <Select
            value={row.format}
            disabled={isFullUrl}
            onValueChange={(format) => update(row.id, { format })}
          >
            <SelectTrigger
              className="w-[230px]"
              aria-label={t("modelApiFormats.formatLabel", {
                index: index + 1,
              })}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="inherit">
                {t("modelApiFormats.inherit", { format: defaultLabel })}
              </SelectItem>
              {Object.entries(FORMATS).map(([format, label]) => (
                <SelectItem key={format} value={format}>
                  {label}
                </SelectItem>
              ))}
              {row.format !== "inherit" && !(row.format in FORMATS) && (
                <SelectItem value={row.format}>{row.format}</SelectItem>
              )}
            </SelectContent>
          </Select>
          <Button
            type="button"
            size="icon"
            variant="ghost"
            aria-label={t("modelApiFormats.removeModel", { index: index + 1 })}
            onClick={() => onChange(rows.filter((item) => item.id !== row.id))}
          >
            <Trash2 className="h-4 w-4" />
          </Button>
        </div>
      ))}
      {error && (
        <p className="text-xs text-destructive" role="alert">
          {t(`modelApiFormats.${error}`)}
        </p>
      )}
    </div>
  );
}
