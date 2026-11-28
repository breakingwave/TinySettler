import {CreateMLCEngine, prebuiltAppConfig} from '@mlc-ai/web-llm';
import {actionChoiceSchema, parseChoice} from './catan-agent.js';
import {boundedDraft, combineStageUsage, selectionMessages, thinkingDeadlines, EXTENDED_REASONING_TOKENS, THINKING_PREFIX} from './catan-thinking.js';
import {CATAN_CONTEXT_TOKENS, catanGamePrompt, catanStatePrompt, catanThinkingGrammar} from './catan-conversation.js';

import {installCatanPrefixCache} from './catan-prefix-cache.js';

let engine;
let loadedModel;
let prefixCache;

async function collect(request, {phase, stageMs, decodeMs}) {
  const started = performance.now();
  prefixCache.lastRequest = null;
  let firstTokenMs = null;
  let usage;
  let finishReason;
  let deadline;
  let decodeTimer;
  let text = '';
  const interrupt = reason => {
    if (deadline) return;
    deadline = reason;
    void engine.interruptGenerate();
  };
  // Cooperative deadlines are checked between GPU operations.
  const stageTimer = setTimeout(() => interrupt('stage_deadline'), stageMs);
  try {
    const stream = await engine.chat.completions.create({
      ...request, stream:true, stream_options:{include_usage:true},
    });
    for await (const chunk of stream) {
      const choice = chunk.choices?.[0];
      const part = choice?.delta?.content;
      if (part) {
        if (firstTokenMs === null) {
          firstTokenMs = performance.now() - started;
          if (decodeMs) decodeTimer = setTimeout(() => interrupt('decode_deadline'), decodeMs);
        }
        text += part;
        const displayText = phase === 'thinking' ? '<think>\n'+THINKING_PREFIX+text : text;
        self.postMessage({type:'token', phase, text:displayText});
      }
      if (chunk.usage) usage = chunk.usage;
      if (choice?.finish_reason) finishReason = choice.finish_reason;
    }
  } finally {
    clearTimeout(stageTimer);
    clearTimeout(decodeTimer);
  }
  text = await engine.getMessage();
  return {text, firstTokenMs, durationMs:performance.now()-started, finishReason, usage,
    cache:prefixCache.lastRequest ?? {mode:'full_prefill', reason:prefixCache.unavailable},
    cutoffReason:deadline ?? (finishReason === 'length' ? 'token_limit' : 'model_stop')};
}

function selectionRequest(messages, state) {
  return {
    messages, temperature:0, top_p:1, max_tokens:32, seed:42,
    extra_body:{enable_thinking:false},
    response_format:{type:'json_object', schema:JSON.stringify(actionChoiceSchema(state.actions))},
  };
}

function hasChoice(text, actions, thinking) {
  if (thinking && !text.includes('</think>')) return false;
  try {
    parseChoice(text, actions);
    return true;
  } catch {
    return false;
  }
}

async function generate({
  state, thinking, reasoningTokens = 256, compareTwo = reasoningTokens >= EXTENDED_REASONING_TOKENS,
  reasoningDecodeMs = thinkingDeadlines(reasoningTokens).reasoningDecodeMs,
  reasoningWallMs = thinkingDeadlines(reasoningTokens).reasoningWallMs,
}) {
  const outputLimit = thinking ? reasoningTokens + 32 : 32;
  const system = {role:'system', content:catanGamePrompt(state.board)};
  const user = {role:'user', content:catanStatePrompt(state, thinking ? reasoningTokens : 0, compareTwo)};
  const messages = [system, user];
  const sampling = {
    temperature:loadedModel.includes('Qwen3.5') ? 1 : 0.6,
    topP:0.95,
    presencePenalty:loadedModel.includes('Qwen3.5') ? 1.5 : 0,
    seed:42,
  };
  const firstPass = thinking
    ? await collect({
      messages,
      temperature:sampling.temperature, top_p:sampling.topP,
      presence_penalty:sampling.presencePenalty, seed:sampling.seed, max_tokens:outputLimit,
      extra_body:{enable_thinking:true},
      response_format:{type:'grammar', grammar:catanThinkingGrammar(state.actions)},
    }, {phase:'thinking', stageMs:reasoningWallMs, decodeMs:reasoningDecodeMs})
    : await collect(selectionRequest(messages, state), {phase:'selection', stageMs:30000});
  const draft = thinking ? boundedDraft(firstPass.text) : null;
  let chosen = firstPass;
  let fallback = null;
  if (thinking && !hasChoice(firstPass.text, state.actions, true)) {
    // Reuse only the fixed prefix. The unfinished thought belongs to this
    // decision and is supplied in this fallback request's dynamic suffix.
    const snapshot = {role:'user', content:catanStatePrompt(state)};
    const fallbackMessages = selectionMessages([system, snapshot], draft);
    chosen = await collect(selectionRequest(fallbackMessages, state), {phase:'selection', stageMs:30000});
    fallback = {prompt:fallbackMessages.at(-1).content, stageBudgetMs:30000, ...chosen};
  }

  const output = thinking && !fallback ? chosen.text.split('</think>').at(-1) : chosen.text;
  return {
    text:output, firstTokenMs:firstPass.firstTokenMs, finishReason:chosen.finishReason,
    usage:fallback ? combineStageUsage(firstPass.usage, chosen.usage) : chosen.usage,
    cache:firstPass.cache,
    prompt:user.content,
    ...(thinking ? {thinking:{
      enabled:true, method:'one-pass-grammar', budgetTokens:reasoningTokens,
      maxOutputTokens:outputLimit, reasoningText:draft, injectedPrefix:THINKING_PREFIX,
      decodeBudgetMs:reasoningDecodeMs, stageBudgetMs:reasoningWallMs,
      rawText:firstPass.text, usage:firstPass.usage, sampling,
      durationMs:firstPass.durationMs, firstTokenMs:firstPass.firstTokenMs,
      finishReason:firstPass.finishReason, cutoffReason:firstPass.cutoffReason,
      reasoningClosed:firstPass.text.includes('</think>'),
    }} : {}),
    ...(fallback ? {selection:fallback} : {}),
  };
}

self.onmessage = async ({data}) => {
  const {id, type} = data;
  try {
    if (type === 'load') {
      loadedModel = data.model;
      const record = prebuiltAppConfig.model_list.find(model => model.model_id === data.model);
      engine = await CreateMLCEngine(data.model, {
        initProgressCallback:progress => self.postMessage({type:'progress', progress}),
      }, {
        context_window_size:CATAN_CONTEXT_TOKENS,
        conv_config:{...record?.overrides?.conv_config, role_empty_sep:'\n<think>\n'+THINKING_PREFIX},
      });
      prefixCache = installCatanPrefixCache(engine, data.model);
      self.postMessage({id, result:{vendor:await engine.getGPUVendor()}});
    } else if (type === 'generate') {
      const result = await generate(data);
      self.postMessage({id, result});
    }
  } catch (error) {
    self.postMessage({id, error:error?.message ?? String(error)});
  }
};
