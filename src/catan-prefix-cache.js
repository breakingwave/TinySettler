// Adapter for the pinned WebLLM 0.2.87 pipeline. Generation uses sequence 0.
// Sequence 1 holds only the rendered system message. TVM forks both attention
// and recurrent state so that the generated reply never alters that prefix.
const ACTIVE = 0;
const PREFIX = 1;
const PAGE_SIZE = 16;

function reserveSequences(pipeline) {
  const {tvm, vm, artifact} = pipeline;
  const shape = values => tvm.makeShapeTuple(values);
  const replacements = [];
  tvm.beginScope();
  try {
    if (pipeline.kvCache) {
      const create = vm.getFunction(artifact?.program.exports.create_kv_cache ?? 'create_tir_paged_kv_cache');
      const cache = create(shape([2]), shape([pipeline.contextWindowSize + 2 * PAGE_SIZE]),
        shape([pipeline.prefillChunkSize]), shape([PAGE_SIZE]), shape([0]));
      replacements.push(['kvCache', cache]);
    }
    if (pipeline.rnnState) {
      const create = vm.getFunction(artifact?.program.exports.create_rnn_state ?? 'create_rnn_state');
      replacements.push(['rnnState', create(shape([2]), shape([pipeline.maxHistorySize]))]);
    }
    for (const [name, replacement] of replacements) {
      pipeline[name].dispose();
      pipeline[name] = tvm.detachFromCurrentScope(replacement);
    }
  } finally {
    tvm.endScope();
  }
}

async function prefillPrefix(pipeline, tokens) {
  const {tvm, prefillChunkSize} = pipeline;
  for (let offset = 0; offset < tokens.length; offset += prefillChunkSize) {
    const chunk = tokens.slice(offset, offset + prefillChunkSize);
    tvm.beginScope();
    try {
      if (pipeline.artifact) {
        const embeddings = pipeline.getArtifactTextEmbeddings(chunk);
        pipeline.artifactPrefillAndForward(embeddings, chunk, new Array(chunk.length).fill(0));
      } else {
        await pipeline.embedAndForward([chunk], chunk.length);
      }
    } finally {
      tvm.endScope();
    }
  }
}

export function installCatanPrefixCache(engine, model) {
  const result = {lastRequest:null};
  let pipeline;
  let fork;
  try {
    [, pipeline] = engine.getLLMStates('Catan prefix cache', model);
    if (pipeline.slidingWindowSize !== -1 || !pipeline.kvCache) {
      throw new Error('The prefix cache requires full-context attention');
    }
    const {tvm} = pipeline;
    tvm.beginScope();
    try {
      fork = tvm.detachFromCurrentScope(tvm.getGlobalFunc('vm.builtin.kv_state_fork_sequence'));
    } finally {
      tvm.endScope();
    }
    reserveSequences(pipeline);
    pipeline.resetChat();
  } catch (error) {
    fork?.dispose();
    result.unavailable = String(error);
    return result;
  }

  const {tvm} = pipeline;
  const active = tvm.scalar(ACTIVE, 'int64');
  const prefix = tvm.scalar(PREFIX, 'int64');
  const fullLength = tvm.scalar(-1, 'int64');
  const clear = pipeline.resetKVCache.bind(pipeline);
  const forward = pipeline.forwardPrefill.bind(pipeline);
  const dispose = pipeline.dispose.bind(pipeline);
  let saved;

  function disable(error) {
    saved = undefined;
    result.unavailable = String(error);
    clear();
    pipeline.filledKVCacheLength = 0;
  }

  pipeline.resetKVCache = () => {
    if (!saved) return clear();
    try {
      for (const state of pipeline.getActiveKVStates()) {
        pipeline.fKVCacheRemoveSequence(state, active);
        pipeline.fKVCacheAddSequence(state, active);
      }
    } catch (error) {
      disable(error);
    }
  };
  pipeline.dispose = () => {
    fork.dispose();
    dispose();
  };

  pipeline.forwardPrefill = async (...args) => {
    const conversation = pipeline.conversation;
    if (result.unavailable || conversation.isTextCompletion || conversation.messages.length) {
      return forward(...args);
    }
    const rendered = conversation.getSystemPrompt();
    const special = conversation.config.system_prefix_token_ids ?? [];
    const key = JSON.stringify([special, rendered]);
    const hit = saved?.key === key;
    let tokens;
    try {
      const states = pipeline.getActiveKVStates();
      if (hit) {
        tokens = saved.tokens;
        for (const state of states) {
          pipeline.fKVCacheRemoveSequence(state, active);
          fork(state, prefix, active, fullLength);
        }
        pipeline.filledKVCacheLength = tokens.length;
      } else {
        if (saved) clear();
        saved = undefined;
        tokens = [...special, ...pipeline.tokenizer.encode(rendered)];
        await prefillPrefix(pipeline, tokens);
        for (const state of states) fork(state, active, prefix, fullLength);
        saved = {key, tokens};
      }
    } catch (error) {
      disable(error);
      return forward(...args);
    }

    // A normally cached conversation has previous messages. Here only the
    // system message is cached, so render the first user and assistant header
    // with the model's template and skip just the system segment.
    const lastRound = conversation.getPromptArrayLastRound;
    const lastArtifactRound = conversation.getArtifactPromptSegmentsLastRound;
    conversation.getPromptArrayLastRound = config => conversation.getPromptArrayInternal(false, 0, config);
    conversation.getArtifactPromptSegmentsLastRound = () => conversation.getArtifactPromptSegmentsInternal(false, 0);
    try {
      const response = await forward(...args);
      result.lastRequest = {
        mode:hit ? 'prefix_hit' : 'prefix_miss',
        prefixTokens:tokens.length,
        cachedTokens:hit ? tokens.length : 0,
        suffixTokens:response.promptLen,
      };
      if (!hit) {
        response.promptLen += tokens.length;
        if (response.promptTokenIds) response.promptTokenIds = [...tokens, ...response.promptTokenIds];
      }
      return response;
    } finally {
      conversation.getPromptArrayLastRound = lastRound;
      conversation.getArtifactPromptSegmentsLastRound = lastArtifactRound;
    }
  };
  return result;
}
