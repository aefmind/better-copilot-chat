import type { ModelConfig, ProviderConfig } from '../types/sharedTypes';
import { Logger } from './logger';

interface ModelsDevContextInfo {
    contextLength?: number;
    maxInputTokens?: number;
    maxOutputTokens?: number;
}

interface ModelsDevEntry {
    id?: string;
    value: unknown;
}

export class ModelsDevContextService {
    private static readonly API_URL = 'https://models.dev/api.json';
    private static readonly CACHE_TTL_MS = 6 * 60 * 60 * 1000;
    private static readonly FETCH_TIMEOUT_MS = 4000;
    private static contextById = new Map<string, ModelsDevContextInfo>();
    private static lastLoaded = 0;
    private static loadPromise: Promise<void> | null = null;

    static async applyContextLengthsToProviders(
        providers: Record<string, ProviderConfig>
    ): Promise<boolean> {
        const loaded = await ModelsDevContextService.ensureLoaded();
        if (!loaded) {
            return false;
        }

        let changed = false;
        for (const provider of Object.values(providers)) {
            if (ModelsDevContextService.applyContextLengthsToModels(provider.models)) {
                changed = true;
            }
        }

        return changed;
    }

    static async applyContextLengthsToProviderConfig(
        providerConfig: ProviderConfig
    ): Promise<boolean> {
        const loaded = await ModelsDevContextService.ensureLoaded();
        if (!loaded) {
            return false;
        }

        return ModelsDevContextService.applyContextLengthsToModels(providerConfig.models);
    }

    private static applyContextLengthsToModels(models: ModelConfig[]): boolean {
        let changed = false;
        for (const model of models) {
            const modelId = model.model || model.id;
            const context = ModelsDevContextService.contextById.get(modelId);
            if (!context) {
                continue;
            }

            const resolved = ModelsDevContextService.resolveTokens(
                model.maxInputTokens,
                model.maxOutputTokens,
                context
            );

            if (resolved.changed) {
                model.maxInputTokens = resolved.maxInputTokens;
                model.maxOutputTokens = resolved.maxOutputTokens;
                changed = true;
            }
        }

        return changed;
    }

    private static resolveTokens(
        currentInput: number,
        currentOutput: number,
        context: ModelsDevContextInfo
    ): { maxInputTokens: number; maxOutputTokens: number; changed: boolean } {
        let maxInputTokens =
            context.maxInputTokens !== undefined
                ? context.maxInputTokens
                : currentInput;
        let maxOutputTokens =
            context.maxOutputTokens !== undefined
                ? context.maxOutputTokens
                : currentOutput;

        const contextLength = context.contextLength;
        if (typeof contextLength === 'number' && contextLength > 1) {
            maxOutputTokens = Math.max(
                1,
                Math.min(maxOutputTokens, contextLength - 1)
            );
            if (context.maxInputTokens === undefined) {
                maxInputTokens = Math.max(1, contextLength - maxOutputTokens);
            } else {
                maxInputTokens = Math.max(
                    1,
                    Math.min(maxInputTokens, contextLength - maxOutputTokens)
                );
            }
        }

        const changed =
            maxInputTokens !== currentInput || maxOutputTokens !== currentOutput;

        return { maxInputTokens, maxOutputTokens, changed };
    }

    private static async ensureLoaded(): Promise<boolean> {
        const now = Date.now();
        if (
            ModelsDevContextService.contextById.size > 0 &&
            now - ModelsDevContextService.lastLoaded < ModelsDevContextService.CACHE_TTL_MS
        ) {
            return true;
        }

        if (!ModelsDevContextService.loadPromise) {
            ModelsDevContextService.loadPromise = ModelsDevContextService.loadContextData().finally(
                () => {
                    ModelsDevContextService.loadPromise = null;
                }
            );
        }

        await ModelsDevContextService.loadPromise;
        return ModelsDevContextService.contextById.size > 0;
    }

    private static async loadContextData(): Promise<void> {
        const controller = new AbortController();
        const timeout = setTimeout(
            () => controller.abort(),
            ModelsDevContextService.FETCH_TIMEOUT_MS
        );

        try {
            const response = await fetch(ModelsDevContextService.API_URL, {
                method: 'GET',
                headers: {
                    Accept: 'application/json'
                },
                signal: controller.signal
            });

            if (!response.ok) {
                const message = `[Models.dev] Failed to fetch models.dev metadata: ${response.status} ${response.statusText}`;
                Logger.warn(message);
                ModelsDevContextService.lastLoaded = Date.now();
                return;
            }

            const payload = (await response.json()) as unknown;
            const parsed = ModelsDevContextService.parsePayload(payload);
            ModelsDevContextService.contextById = parsed;
            ModelsDevContextService.lastLoaded = Date.now();

            Logger.debug(`[Models.dev] Loaded ${parsed.size} model context records`);
        } catch (error) {
            if (
                error instanceof Error &&
                error.name === 'AbortError'
            ) {
                Logger.warn('[Models.dev] Fetch timed out');
            } else {
                Logger.warn('[Models.dev] Failed to load context metadata', error);
            }
            ModelsDevContextService.lastLoaded = Date.now();
        } finally {
            clearTimeout(timeout);
        }
    }

    private static parsePayload(payload: unknown): Map<string, ModelsDevContextInfo> {
        const entries = ModelsDevContextService.extractEntries(payload);
        const map = new Map<string, ModelsDevContextInfo>();

        for (const entry of entries) {
            const record = ModelsDevContextService.normalizeRecord(entry.value);
            if (!record) {
                continue;
            }

            const id =
                ModelsDevContextService.getStringValue(record, [
                    'id',
                    'model',
                    'model_id',
                    'modelId',
                    'name',
                    'slug'
                ]) || entry.id;

            if (!id) {
                continue;
            }

            const context = ModelsDevContextService.extractContextInfo(record);
            if (
                context.contextLength === undefined &&
                context.maxInputTokens === undefined &&
                context.maxOutputTokens === undefined
            ) {
                continue;
            }

            map.set(id, context);
        }

        return map;
    }

    private static extractEntries(payload: unknown): ModelsDevEntry[] {
        if (Array.isArray(payload)) {
            return payload.map((value) => ({ value }));
        }

        if (!payload || typeof payload !== 'object') {
            return [];
        }

        const record = payload as Record<string, unknown>;
        const candidates = ['models', 'data', 'items'];

        for (const key of candidates) {
            const candidate = record[key];
            if (Array.isArray(candidate)) {
                return candidate.map((value) => ({ value }));
            }
            if (candidate && typeof candidate === 'object') {
                return Object.entries(candidate as Record<string, unknown>).map(
                    ([entryId, value]) => ({ id: entryId, value })
                );
            }
        }

        return Object.entries(record).map(([entryId, value]) => ({
            id: entryId,
            value
        }));
    }

    private static normalizeRecord(
        value: unknown
    ): Record<string, unknown> | null {
        if (!value || typeof value !== 'object') {
            return null;
        }
        return value as Record<string, unknown>;
    }

    private static extractContextInfo(
        record: Record<string, unknown>
    ): ModelsDevContextInfo {
        const containers = ModelsDevContextService.collectContainers(record);

        const contextLength = ModelsDevContextService.getNumberValueFromContainers(
            containers,
            [
                'context_length',
                'contextLength',
                'max_context_length',
                'maxContextLength',
                'context_window',
                'contextWindow',
                'max_context_tokens',
                'maxContextTokens',
                'context'
            ]
        );

        const maxInputTokens = ModelsDevContextService.getNumberValueFromContainers(
            containers,
            [
                'max_input_tokens',
                'maxInputTokens',
                'input_tokens',
                'inputTokens'
            ]
        );

        const maxOutputTokens = ModelsDevContextService.getNumberValueFromContainers(
            containers,
            [
                'max_output_tokens',
                'maxOutputTokens',
                'output_tokens',
                'outputTokens',
                'max_completion_tokens',
                'maxCompletionTokens',
                'max_tokens'
            ]
        );

        return { contextLength, maxInputTokens, maxOutputTokens };
    }

    private static collectContainers(
        record: Record<string, unknown>
    ): Record<string, unknown>[] {
        const containers: Record<string, unknown>[] = [record];
        const nestedKeys = [
            'limits',
            'metadata',
            'context',
            'tokens',
            'capabilities'
        ];

        for (const key of nestedKeys) {
            const value = record[key];
            if (value && typeof value === 'object') {
                containers.push(value as Record<string, unknown>);
            }
        }

        return containers;
    }

    private static getNumberValueFromContainers(
        containers: Record<string, unknown>[],
        keys: string[]
    ): number | undefined {
        for (const container of containers) {
            const value = ModelsDevContextService.getNumberValue(container, keys);
            if (value !== undefined) {
                return value;
            }
        }
        return undefined;
    }

    private static getNumberValue(
        record: Record<string, unknown>,
        keys: string[]
    ): number | undefined {
        for (const key of keys) {
            const value = record[key];
            if (typeof value === 'number' && Number.isFinite(value)) {
                return value;
            }
            if (typeof value === 'string') {
                const parsed = Number(value);
                if (!Number.isNaN(parsed) && Number.isFinite(parsed)) {
                    return parsed;
                }
            }
        }
        return undefined;
    }

    private static getStringValue(
        record: Record<string, unknown>,
        keys: string[]
    ): string | undefined {
        for (const key of keys) {
            const value = record[key];
            if (typeof value === 'string' && value.trim().length > 0) {
                return value.trim();
            }
        }
        return undefined;
    }
}
