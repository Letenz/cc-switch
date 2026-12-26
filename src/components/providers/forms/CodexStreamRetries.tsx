import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { fieldClass } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import {
  CODEX_DEFAULT_STREAM_RETRIES,
  CODEX_MAX_STREAM_RETRIES,
  codexStreamRetries,
  setCodexStreamRetries,
} from "@/utils/codexConfigUtils";

export function CodexStreamRetries({
  config,
  onChange,
}: {
  config: string;
  onChange: (config: string) => void;
}) {
  const { t } = useTranslation();
  const retries = useMemo(() => codexStreamRetries(config), [config]);
  const [previous, setPrevious] = useState(CODEX_DEFAULT_STREAM_RETRIES);
  const [empty, setEmpty] = useState(false);
  if (retries === undefined) return null;

  const enabled = retries > 0;
  return (
    <div className="space-y-1">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-fg-2">
        <label className="inline-flex cursor-pointer items-center gap-2">
          <input
            type="checkbox"
            className="ui-checkbox"
            checked={enabled}
            onChange={(event) => {
              if (enabled) setPrevious(retries);
              setEmpty(false);
              onChange(
                setCodexStreamRetries(
                  config,
                  event.target.checked ? previous : 0,
                ),
              );
            }}
          />
          {t("codexConfig.autoReconnect")}
        </label>
        <label className="inline-flex items-center gap-2">
          {t("codexConfig.reconnectAttempts")}
          <input
            className={cn(fieldClass, "h-7 w-20 px-2")}
            type="number"
            inputMode="numeric"
            min={1}
            max={CODEX_MAX_STREAM_RETRIES}
            step={1}
            disabled={!enabled}
            value={empty ? "" : retries || previous}
            onBlur={() => setEmpty(false)}
            onChange={(event) => {
              setEmpty(event.target.value === "");
              const count = event.target.valueAsNumber;
              if (
                Number.isInteger(count) &&
                count >= 1 &&
                count <= CODEX_MAX_STREAM_RETRIES
              ) {
                onChange(setCodexStreamRetries(config, count));
              }
            }}
          />
        </label>
      </div>
      <p className="text-xs text-fg-2">{t("codexConfig.autoReconnectHint")}</p>
    </div>
  );
}
