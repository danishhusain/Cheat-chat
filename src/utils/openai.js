const { getSystemPrompt } = require('./prompts');
const { sendToRenderer, initializeNewSession, saveConversationTurn } = require('./gemini');
const { getCredentials } = require('../storage');

// OpenAI-compatible providers. They share the same transcription and chat completion endpoints.
const PROVIDERS = {
    openai: { label: 'OpenAI', baseUrl: 'https://api.openai.com/v1', credentialKey: 'openaiKey' },
    groq: { label: 'Groq', baseUrl: 'https://api.groq.com/openai/v1', credentialKey: 'groqKey' },
};
const SAMPLE_RATE = 24000;

let provider = PROVIDERS.openai;
let apiKey = null;
let chatModel = null;
let visionModel = null;
let transcriptionModel = null;
let conversationHistory = [];
let currentSystemPrompt = null;
let isOpenAiActive = false;

let isSpeaking = false;
let speechBuffers = [];
let silenceFrameCount = 0;
let speechFrameCount = 0;

// Same energy-based VAD settings as local mode (VERY_AGGRESSIVE)
const vadConfig = { energyThreshold: 0.02, speechFramesRequired: 2, silenceFramesRequired: 15 };

function calculateRms(pcm16Buffer) {
    const samples = pcm16Buffer.length / 2;
    if (samples === 0) return 0;

    let sumSquares = 0;
    for (let i = 0; i < samples; i++) {
        const sample = pcm16Buffer.readInt16LE(i * 2) / 32768;
        sumSquares += sample * sample;
    }

    return Math.sqrt(sumSquares / samples);
}

function processVad(pcm16Buffer) {
    const rms = calculateRms(pcm16Buffer);
    const isVoice = rms > vadConfig.energyThreshold;

    if (isVoice) {
        speechFrameCount += 1;
        silenceFrameCount = 0;

        if (!isSpeaking && speechFrameCount >= vadConfig.speechFramesRequired) {
            isSpeaking = true;
            speechBuffers = [];
            console.log(`[${provider.label}] Speech started (RMS:`, rms.toFixed(4), ')');
            sendToRenderer('update-status', 'Listening... (speech detected)');
        }
    } else {
        silenceFrameCount += 1;
        speechFrameCount = 0;

        if (isSpeaking && silenceFrameCount >= vadConfig.silenceFramesRequired) {
            isSpeaking = false;
            const audioData = Buffer.concat(speechBuffers);
            speechBuffers = [];
            console.log(`[${provider.label}] Speech ended, accumulated`, audioData.length, 'bytes');
            sendToRenderer('update-status', 'Transcribing...');
            handleSpeechEnd(audioData);
            return;
        }
    }

    if (isSpeaking) {
        speechBuffers.push(Buffer.from(pcm16Buffer));
    }
}

function createWavBuffer(pcm16Buffer) {
    const header = Buffer.alloc(44);
    const byteRate = SAMPLE_RATE * 2;

    header.write('RIFF', 0);
    header.writeUInt32LE(36 + pcm16Buffer.length, 4);
    header.write('WAVE', 8);
    header.write('fmt ', 12);
    header.writeUInt32LE(16, 16);
    header.writeUInt16LE(1, 20);
    header.writeUInt16LE(1, 22);
    header.writeUInt32LE(SAMPLE_RATE, 24);
    header.writeUInt32LE(byteRate, 28);
    header.writeUInt16LE(2, 32);
    header.writeUInt16LE(16, 34);
    header.write('data', 36);
    header.writeUInt32LE(pcm16Buffer.length, 40);

    return Buffer.concat([header, pcm16Buffer]);
}

async function readErrorMessage(response) {
    const errorText = await response.text();
    try {
        return JSON.parse(errorText).error?.message || errorText;
    } catch {
        return errorText;
    }
}

async function transcribeAudio(pcm16Buffer) {
    const formData = new FormData();
    formData.append('file', new Blob([createWavBuffer(pcm16Buffer)], { type: 'audio/wav' }), 'speech.wav');
    formData.append('model', transcriptionModel);
    formData.append('response_format', 'json');

    const response = await fetch(`${provider.baseUrl}/audio/transcriptions`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${apiKey}` },
        body: formData,
    });

    if (!response.ok) {
        throw new Error(`${provider.label} transcription failed (HTTP ${response.status}): ${await readErrorMessage(response)}`);
    }

    const result = await response.json();
    const text = result.text?.trim() || '';
    console.log(`[${provider.label}] Transcription:`, text);
    return text;
}

async function handleSpeechEnd(audioData) {
    if (!isOpenAiActive) return;

    // Skip clips shorter than ~0.5s
    if (audioData.length < SAMPLE_RATE) {
        console.log(`[${provider.label}] Audio too short, skipping`);
        sendToRenderer('update-status', 'Listening...');
        return;
    }

    try {
        const transcription = await transcribeAudio(audioData);
        const answered = Boolean(transcription && transcription.length >= 2);
        // Lets the session window show what was heard above the answer
        sendToRenderer('transcription', { text: transcription, answered });

        if (!answered) {
            console.log(`[${provider.label}] Empty transcription, skipping`);
            sendToRenderer('update-status', 'Listening... (no clear speech)');
            return;
        }

        sendToRenderer('update-status', 'Generating response...');
        await sendToChat(transcription);
    } catch (error) {
        console.error(`[${provider.label}] Error:`, error);
        sendToRenderer('update-status', `${provider.label} error: ` + error.message);
    }
}

// Some hosted models (e.g. Qwen) stream their reasoning inline as <think>...</think>; never show it.
function stripThinking(text) {
    return text.replace(/<think>[\s\S]*?(<\/think>\s*|$)/g, '');
}

async function readStreamingResponse(response, onText) {
    const decoder = new TextDecoder();
    let pendingText = '';
    let fullText = '';
    let visibleText = '';

    for await (const chunk of response.body) {
        pendingText += decoder.decode(chunk, { stream: true });
        const lines = pendingText.split('\n');
        pendingText = lines.pop() || '';

        for (const line of lines) {
            if (!line.startsWith('data: ')) continue;

            const data = line.slice(6).trim();
            if (!data || data === '[DONE]') continue;

            const event = JSON.parse(data);
            const token = event.choices?.[0]?.delta?.content || '';
            if (!token) continue;

            fullText += token;
            const nextVisibleText = stripThinking(fullText);
            if (nextVisibleText.trim() && nextVisibleText !== visibleText) {
                visibleText = nextVisibleText;
                onText(visibleText);
            }
        }
    }

    return visibleText;
}

async function requestChat(messages, onText, model = chatModel) {
    const response = await fetch(`${provider.baseUrl}/chat/completions`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify({
            model,
            messages,
            stream: true,
            max_completion_tokens: 2048,
        }),
    });

    if (!response.ok || !response.body) {
        throw new Error(`${provider.label} returned HTTP ${response.status}: ${await readErrorMessage(response)}`);
    }

    return readStreamingResponse(response, onText);
}

function pushHistory(message) {
    conversationHistory.push(message);
    if (conversationHistory.length > 20) {
        conversationHistory = conversationHistory.slice(-20);
    }
}

async function streamReply(messages, userText, model = chatModel) {
    let isFirst = true;
    const fullText = await requestChat(
        messages,
        text => {
            sendToRenderer(isFirst ? 'new-response' : 'update-response', text);
            isFirst = false;
        },
        model
    );

    if (fullText.trim()) {
        pushHistory({ role: 'assistant', content: fullText.trim() });
        saveConversationTurn(userText, fullText);
    }

    sendToRenderer('update-status', 'Listening...');
    return fullText;
}

async function sendToChat(text) {
    pushHistory({ role: 'user', content: text.trim() });
    const messages = [{ role: 'system', content: currentSystemPrompt }, ...conversationHistory];
    return streamReply(messages, text);
}

// Verify the key and that every model we will call is available, before starting capture
async function verifyModels(models) {
    const response = await fetch(`${provider.baseUrl}/models`, {
        headers: { Authorization: `Bearer ${apiKey}` },
    });
    if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${await readErrorMessage(response)}`);
    }

    const result = await response.json();
    const availableIds = new Set((result.data || []).map(entry => entry.id));
    const missing = models.filter(id => !availableIds.has(id));
    if (missing.length > 0) {
        throw new Error(`Model not available: ${missing.join(', ')}`);
    }
}

/**
 * @param {string} model chat model for spoken questions and typed messages
 * @param {string} sttModel speech-to-text model
 * @param {string} profile
 * @param {string} customPrompt
 * @param {{ providerId?: 'openai' | 'groq', visionModel?: string }} [options]
 *        visionModel answers screenshots; defaults to the chat model
 */
async function initializeOpenAiSession(model, sttModel, profile, customPrompt, options = {}) {
    const providerId = options.providerId || 'openai';
    if (!Object.hasOwn(PROVIDERS, providerId)) {
        console.error('Unknown OpenAI-compatible provider:', providerId);
        return false;
    }

    closeOpenAiSession();
    provider = PROVIDERS[providerId];
    const imageModel = options.visionModel || model;

    console.log(`[${provider.label}] Initializing session:`, { model, imageModel, sttModel, profile });
    sendToRenderer('session-initializing', true);

    try {
        apiKey = (getCredentials()[provider.credentialKey] || '').trim();
        if (!apiKey) {
            throw new Error(`No ${provider.label} API key configured`);
        }

        await verifyModels([...new Set([model, imageModel])]);

        chatModel = model;
        visionModel = imageModel;
        transcriptionModel = sttModel;
        currentSystemPrompt = getSystemPrompt(profile, customPrompt, false);
        conversationHistory = [];
        isSpeaking = false;
        speechBuffers = [];
        silenceFrameCount = 0;
        speechFrameCount = 0;

        initializeNewSession(profile, customPrompt);
        isOpenAiActive = true;
        sendToRenderer('session-initializing', false);
        sendToRenderer('update-status', `${provider.label} ready - Listening...`);
        return true;
    } catch (error) {
        const label = provider.label;
        console.error(`[${label}] Initialization error:`, error);
        closeOpenAiSession();
        sendToRenderer('session-initializing', false);
        sendToRenderer('update-status', `${label} error: ` + error.message);
        return false;
    }
}

function processOpenAiAudio(monoChunk24k) {
    if (!isOpenAiActive) return;
    processVad(monoChunk24k);
}

function closeOpenAiSession() {
    isOpenAiActive = false;
    apiKey = null;
    chatModel = null;
    visionModel = null;
    transcriptionModel = null;
    isSpeaking = false;
    speechBuffers = [];
    silenceFrameCount = 0;
    speechFrameCount = 0;
    conversationHistory = [];
    currentSystemPrompt = null;
}

async function sendOpenAiText(text) {
    if (!isOpenAiActive) {
        return { success: false, error: `No active ${provider.label} session` };
    }

    try {
        sendToRenderer('update-status', 'Generating response...');
        await sendToChat(text);
        return { success: true };
    } catch (error) {
        console.error(`[${provider.label}] Text error:`, error);
        sendToRenderer('update-status', `${provider.label} error: ` + error.message);
        return { success: false, error: error.message };
    }
}

async function sendOpenAiImage(base64Data, prompt) {
    if (!isOpenAiActive) {
        return { success: false, error: `No active ${provider.label} session` };
    }

    const userMessage = {
        role: 'user',
        content: [
            { type: 'text', text: prompt },
            { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${base64Data}` } },
        ],
    };

    try {
        sendToRenderer('update-status', 'Analyzing image...');
        const messages = [{ role: 'system', content: currentSystemPrompt }, ...conversationHistory, userMessage];
        // Only the text prompt is kept in history to avoid resending screenshots
        pushHistory({ role: 'user', content: prompt });
        const fullText = await streamReply(messages, prompt, visionModel);
        return { success: true, text: fullText, model: visionModel };
    } catch (error) {
        console.error(`[${provider.label}] Image error:`, error);
        sendToRenderer('update-status', `${provider.label} image error: ` + error.message);
        return { success: false, error: error.message };
    }
}

module.exports = {
    initializeOpenAiSession,
    processOpenAiAudio,
    closeOpenAiSession,
    sendOpenAiText,
    sendOpenAiImage,
};
