import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import os
import time
import re
import unicodedata
import numpy as np
import pandas as pd
from collections import Counter

st.set_page_config(
    page_title="CSCK507 Natural Language Processing and Understanding Final Assignment - Group B",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2.5rem 1rem;
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #ec4899 100%);
        color: white;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .main-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
    }
    
    .main-header h2 {
        font-size: 1.4rem;
        font-weight: 400;
        margin-bottom: 0.5rem;
        opacity: 0.95;
    }
    
    .main-header p {
        font-size: 1.1rem;
        margin: 0;
        opacity: 0.9;
    }
    
    .chat-message {
        padding: 1.5rem;
        border-radius: 16px;
        margin: 1.5rem 0;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
        border: 1px solid rgba(0, 0, 0, 0.06);
        position: relative;
    }
    
    .user-message {
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        border-left: 4px solid #3b82f6;
        margin-bottom: 2rem;
    }
    
    .model-response {
        background: linear-gradient(135deg, #f9fafb 0%, #f3f4f6 100%);
        border-left: 4px solid #10b981;
        margin-bottom: 1rem;
        position: relative;
    }
    
    .model-title {
        font-weight: 700;
        color: #059669;
        font-size: 1.1rem;
        margin-bottom: 0.75rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #d1fae5;
    }
    
    .response-text {
        margin: 0.75rem 0;
        line-height: 1.6;
        color: #374151;
        font-size: 1rem;
    }
    
    .response-time {
        font-size: 0.85rem;
        color: #6b7280;
        font-style: italic;
        margin-top: 0.75rem;
    }
    
    .sidebar-content {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        padding: 1.5rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        border: 1px solid #e2e8f0;
    }
    
    .model-status {
        padding: 0.75rem 1rem;
        border-radius: 12px;
        margin: 0.5rem 0;
        font-size: 0.9rem;
        font-weight: 500;
    }
    
    .status-loaded {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        color: #065f46;
        border: 1px solid #6ee7b7;
    }
    
    .status-error {
        background: linear-gradient(135deg, #fecaca 0%, #fca5a5 100%);
        color: #7f1d1d;
        border: 1px solid #f87171;
    }
    
    .system-info {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        border: 1px solid #f59e0b;
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
        color: #92400e;
        font-weight: 500;
    }
    
    .conversation-header {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        padding: 1rem 1.5rem;
        border-radius: 16px;
        margin: 2rem 0 1rem 0;
        border-left: 4px solid #0ea5e9;
    }
    
    .conversation-header h3 {
        margin: 0;
        color: #0c4a6e;
    }
    
    .footer {
        text-align: center;
        color: #6b7280;
        margin-top: 3rem;
        padding: 2rem 0;
        border-top: 1px solid #e5e7eb;
        background: linear-gradient(135deg, #f9fafb 0%, #f3f4f6 100%);
        border-radius: 16px;
    }
    
    .footer p {
        margin: 0.5rem 0;
    }
    
    .status-indicator {
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-size: 0.9rem;
        font-weight: 500;
        margin: 0.25rem;
    }
    
    .stDeployButton { display: none; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    
    .stButton > button {
        border-radius: 12px;
        border: none;
        background: linear-gradient(135deg, #dc2626 0%, #991b1b 100%);
        color: white;
        font-weight: 600;
        padding: 0.75rem 1.5rem;
        box-shadow: 0 4px 12px rgba(220, 38, 38, 0.3);
    }
</style>
""", unsafe_allow_html=True)

USE_CUDA = torch.cuda.is_available()
device = torch.device("cuda" if USE_CUDA else "cpu")

class EnhancedBahdanauAttention(nn.Module):
    def __init__(self, hidden_size):
        super(EnhancedBahdanauAttention, self).__init__()
        self.hidden_size = hidden_size
        self.W_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_k = nn.Linear(hidden_size, hidden_size, bias=False) 
        self.W_v = nn.Linear(hidden_size, 1, bias=False)
        self.tanh = nn.Tanh()

    def forward(self, decoder_hidden, encoder_outputs):
        batch_size = encoder_outputs.size(1)
        max_length = encoder_outputs.size(0)
        
        decoder_hidden_expanded = decoder_hidden.expand(max_length, batch_size, self.hidden_size)
        
        energy = self.W_v(self.tanh(
            self.W_q(decoder_hidden_expanded) + self.W_k(encoder_outputs)
        )).squeeze(2)
        
        attention_weights = F.softmax(energy.transpose(0, 1), dim=1)
        return attention_weights.unsqueeze(1)

class EnhancedLuongAttention(nn.Module):
    def __init__(self, method, hidden_size):
        super(EnhancedLuongAttention, self).__init__()
        self.method = method
        self.hidden_size = hidden_size
        
        if self.method == 'general':
            self.attn = nn.Linear(self.hidden_size, hidden_size)
        elif self.method == 'concat':
            self.attn = nn.Linear(self.hidden_size * 2, hidden_size)
            self.v = nn.Parameter(torch.FloatTensor(hidden_size))

    def dot_score(self, hidden, encoder_output):
        return torch.sum(hidden * encoder_output, dim=2)

    def general_score(self, hidden, encoder_output):
        energy = self.attn(encoder_output)
        return torch.sum(hidden * energy, dim=2)

    def concat_score(self, hidden, encoder_output):
        energy = self.attn(torch.cat((hidden.expand(encoder_output.size(0), -1, -1), encoder_output), 2)).tanh()
        return torch.sum(self.v * energy, dim=2)

    def forward(self, hidden, encoder_outputs):
        if self.method == 'general':
            attn_energies = self.general_score(hidden, encoder_outputs)
        elif self.method == 'concat':
            attn_energies = self.concat_score(hidden, encoder_outputs)
        elif self.method == 'dot':
            attn_energies = self.dot_score(hidden, encoder_outputs)

        attn_energies = attn_energies.t()
        return F.softmax(attn_energies, dim=1).unsqueeze(1)

class YourEnhancedEncoderRNN(nn.Module):
    def __init__(self, hidden_size, embedding, n_layers=1, dropout=0, use_bridge=True):
        super(YourEnhancedEncoderRNN, self).__init__()
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.embedding = embedding
        self.use_bridge = use_bridge
        
        self.gru = nn.GRU(hidden_size, hidden_size, n_layers,
                          dropout=(0 if n_layers == 1 else dropout), 
                          bidirectional=True)
        
        self.layer_norm = nn.LayerNorm(hidden_size)
        
        if self.use_bridge:
            self.bridge = nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.Tanh(),
                nn.Dropout(dropout)
            )

    def forward(self, input_seq, input_lengths, hidden=None):
        embedded = self.embedding(input_seq)
        embedded = self.layer_norm(embedded)
        
        packed = nn.utils.rnn.pack_padded_sequence(embedded, input_lengths, enforce_sorted=False)
        outputs, hidden = self.gru(packed, hidden)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs)
        
        outputs = outputs[:, :, :self.hidden_size] + outputs[:, :, self.hidden_size:]
        
        if self.use_bridge and hidden.size(0) > self.n_layers:
            batch_size = hidden.size(1)
            forward_hidden = hidden[-2]
            backward_hidden = hidden[-1]
            
            final_hidden = torch.cat([forward_hidden, backward_hidden], dim=1)
            bridged_hidden = self.bridge(final_hidden)
            
            bridged_hidden = bridged_hidden.unsqueeze(0).repeat(self.n_layers, 1, 1)
        else:
            bridged_hidden = hidden[:self.n_layers]
            
        return outputs, bridged_hidden

class YourEnhancedDecoderRNN(nn.Module):
    def __init__(self, attn_model, embedding, hidden_size, output_size, n_layers=1, dropout=0.1):
        super(YourEnhancedDecoderRNN, self).__init__()
        
        self.attn_model = attn_model
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.n_layers = n_layers
        self.dropout = dropout
        
        self.embedding = embedding
        self.embedding_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_size, hidden_size, n_layers, 
                         dropout=(0 if n_layers == 1 else dropout))
        
        if attn_model == 'bahdanau':
            self.attention = EnhancedBahdanauAttention(hidden_size)
        else:
            self.attention = EnhancedLuongAttention(attn_model, hidden_size)
        
        self.concat = nn.Linear(hidden_size * 2, hidden_size)
        self.out = nn.Linear(hidden_size, output_size)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, input_step, last_hidden, encoder_outputs):
        if last_hidden.size(0) != self.n_layers:
            if last_hidden.size(0) > self.n_layers:
                last_hidden = last_hidden[:self.n_layers]
            else:
                last_layer = last_hidden[-1].unsqueeze(0)
                while last_hidden.size(0) < self.n_layers:
                    last_hidden = torch.cat([last_hidden, last_layer], dim=0)
        
        embedded = self.embedding(input_step)
        embedded = self.embedding_dropout(embedded)
        
        rnn_output, hidden = self.gru(embedded, last_hidden)
        
        if self.attn_model == 'bahdanau':
            attn_weights = self.attention(rnn_output, encoder_outputs)
        else:
            attn_weights = self.attention(rnn_output, encoder_outputs)
        
        context = attn_weights.bmm(encoder_outputs.transpose(0, 1))
        
        rnn_output = rnn_output.squeeze(0)
        context = context.squeeze(1)
        concat_input = torch.cat((rnn_output, context), 1)
        concat_output = torch.tanh(self.concat(concat_input))
        concat_output = self.layer_norm(concat_output)
        
        output = self.out(concat_output)
        output = F.softmax(output, dim=1)
        
        return output, hidden

class YourEnhancedGreedySearchDecoder(nn.Module):
    def __init__(self, encoder, decoder):
        super(YourEnhancedGreedySearchDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, input_seq, input_length, max_length):
        encoder_outputs, encoder_hidden = self.encoder(input_seq, input_length)
        
        batch_size = encoder_hidden.size(1)
        hidden_size = encoder_hidden.size(2)
        
        decoder_hidden = encoder_hidden[:self.decoder.n_layers].contiguous()
        
        while decoder_hidden.size(0) < self.decoder.n_layers:
            last_layer = decoder_hidden[-1:].clone()
            decoder_hidden = torch.cat([decoder_hidden, last_layer], dim=0)
        
        decoder_input = torch.ones(1, 1, device=device, dtype=torch.long) * SOS_token
        all_tokens = []
        all_scores = []
        
        for step in range(max_length):
            try:
                decoder_output, decoder_hidden = self.decoder(decoder_input, decoder_hidden, encoder_outputs)
                decoder_scores, decoder_input = torch.max(decoder_output, dim=1)
                
                next_token = decoder_input.item()
                all_tokens.append(next_token)
                all_scores.append(decoder_scores.item())
                
                if next_token == EOS_token:
                    break
                    
                decoder_input = torch.LongTensor([[next_token]]).to(device)
                
            except RuntimeError as e:
                if "Expected hidden size" in str(e):
                    decoder_hidden = decoder_hidden.view(self.decoder.n_layers, batch_size, hidden_size)
                    try:
                        decoder_output, decoder_hidden = self.decoder(decoder_input, decoder_hidden, encoder_outputs)
                        decoder_scores, decoder_input = torch.max(decoder_output, dim=1)
                        
                        next_token = decoder_input.item()
                        all_tokens.append(next_token)
                        all_scores.append(decoder_scores.item())
                        
                        if next_token == EOS_token:
                            break
                            
                        decoder_input = torch.LongTensor([[next_token]]).to(device)
                    except:
                        break
                else:
                    break
                
        if all_tokens:
            all_tokens_tensor = torch.LongTensor(all_tokens).to(device)
            all_scores_tensor = torch.FloatTensor(all_scores).to(device)
        else:
            all_tokens_tensor = torch.LongTensor([UNK_token]).to(device)
            all_scores_tensor = torch.FloatTensor([0.0]).to(device)
                
        return all_tokens_tensor, all_scores_tensor

def improved_unicode_to_ascii(s):
    return ''.join(
        c for c in unicodedata.normalize('NFKD', s)
        if unicodedata.category(c) != 'Mn'
    )

PAD_token = 0
SOS_token = 1
EOS_token = 2
UNK_token = 3

class LuongAttention(nn.Module):
    def __init__(self, method, hidden_size):
        super(LuongAttention, self).__init__()
        self.method = method
        self.hidden_size = hidden_size
        
        if self.method not in ['dot', 'general', 'concat']:
            raise ValueError(f"{self.method} is not an appropriate attention method.")
            
        if self.method == 'general':
            self.attn = nn.Linear(self.hidden_size, hidden_size)
        elif self.method == 'concat':
            self.attn = nn.Linear(self.hidden_size * 2, hidden_size)
            self.v = nn.Parameter(torch.FloatTensor(hidden_size))

    def dot_score(self, hidden, encoder_output):
        return torch.sum(hidden * encoder_output, dim=2)

    def general_score(self, hidden, encoder_output):
        energy = self.attn(encoder_output)
        return torch.sum(hidden * energy, dim=2)

    def concat_score(self, hidden, encoder_output):
        energy = self.attn(torch.cat((hidden.expand(encoder_output.size(0), -1, -1), encoder_output), 2)).tanh()
        return torch.sum(self.v * energy, dim=2)

    def forward(self, hidden, encoder_outputs):
        if self.method == 'general':
            attn_energies = self.general_score(hidden, encoder_outputs)
        elif self.method == 'concat':
            attn_energies = self.concat_score(hidden, encoder_outputs)
        elif self.method == 'dot':
            attn_energies = self.dot_score(hidden, encoder_outputs)
        
        attn_energies = attn_energies.t()
        return F.softmax(attn_energies, dim=1).unsqueeze(1)

class BahdanauAttention(nn.Module):
    def __init__(self, hidden_size):
        super(BahdanauAttention, self).__init__()
        self.hidden_size = hidden_size
        self.attn = nn.Linear(self.hidden_size * 2, hidden_size)
        self.v = nn.Parameter(torch.FloatTensor(hidden_size))

    def forward(self, hidden, encoder_outputs):
        timestep = encoder_outputs.size(0)
        h = hidden.repeat(timestep, 1, 1).transpose(0, 1)
        encoder_outputs = encoder_outputs.transpose(0, 1)
        
        attn_energies = self.score(h, encoder_outputs)
        return F.softmax(attn_energies, dim=1).unsqueeze(1)

    def score(self, hidden, encoder_outputs):
        energy = torch.tanh(self.attn(torch.cat([hidden, encoder_outputs], 2)))
        energy = energy.transpose(2, 1)
        
        v = self.v.repeat(encoder_outputs.data.shape[0], 1).unsqueeze(1)
        energy = torch.bmm(v, energy)
        return energy.squeeze(1)

class EnhancedEncoderRNN(nn.Module):
    def __init__(self, hidden_size, embedding, n_layers=1, dropout=0):
        super(EnhancedEncoderRNN, self).__init__()
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.embedding = embedding
        
        self.gru = nn.GRU(hidden_size, hidden_size, n_layers,
                          dropout=(0 if n_layers == 1 else dropout),
                          bidirectional=True)
        
        self.bridge = nn.Linear(hidden_size * 2, hidden_size)
    
    def forward(self, input_seq, input_lengths, hidden=None):
        embedded = self.embedding(input_seq)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, input_lengths, enforce_sorted=False)
        outputs, hidden = self.gru(packed, hidden)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs)
        
        outputs = outputs[:, :, :self.hidden_size] + outputs[:, :, self.hidden_size:]
        
        if hidden.size(0) > self.n_layers:
            forward_hidden = hidden[-2]
            backward_hidden = hidden[-1]
            combined = torch.cat((forward_hidden, backward_hidden), dim=1)
            hidden = torch.tanh(self.bridge(combined)).unsqueeze(0)
        
        return outputs, hidden

class LuongAttnDecoderRNN(nn.Module):
    def __init__(self, attn_model, embedding, hidden_size, output_size, n_layers=1, dropout=0.1):
        super(LuongAttnDecoderRNN, self).__init__()
        self.attn_model = attn_model
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.n_layers = n_layers
        
        self.embedding = embedding
        self.embedding_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_size, hidden_size, n_layers,
                          dropout=(0 if n_layers == 1 else dropout))
        self.attention = LuongAttention(attn_model, hidden_size)
        self.concat = nn.Linear(hidden_size * 2, hidden_size)
        self.out = nn.Linear(hidden_size, output_size)

    def forward(self, input_step, last_hidden, encoder_outputs):
        embedded = self.embedding(input_step)
        embedded = self.embedding_dropout(embedded)
        
        rnn_output, hidden = self.gru(embedded, last_hidden)
        
        attn_weights = self.attention(rnn_output, encoder_outputs)
        context = attn_weights.bmm(encoder_outputs.transpose(0, 1))
        
        context = context.squeeze(1)
        rnn_output = rnn_output.squeeze(0)
        
        concat_input = torch.cat((rnn_output, context), 1)
        concat_output = torch.tanh(self.concat(concat_input))
        
        output = self.out(concat_output)
        output = F.log_softmax(output, dim=1)
        
        return output.unsqueeze(0), hidden

class BahdanauAttnDecoderRNN(nn.Module):
    def __init__(self, embedding, hidden_size, output_size, n_layers=1, dropout=0.1):
        super(BahdanauAttnDecoderRNN, self).__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.n_layers = n_layers
        
        self.embedding = embedding
        self.embedding_dropout = nn.Dropout(dropout)
        self.attention = BahdanauAttention(hidden_size)
        self.gru = nn.GRU(hidden_size * 2, hidden_size, n_layers,
                          dropout=(0 if n_layers == 1 else dropout))
        self.out = nn.Linear(hidden_size, output_size)

    def forward(self, input_step, last_hidden, encoder_outputs):
        embedded = self.embedding(input_step)
        embedded = self.embedding_dropout(embedded)
        
        attn_weights = self.attention(last_hidden[-1].unsqueeze(0), encoder_outputs)
        context = attn_weights.bmm(encoder_outputs.transpose(0, 1))
        context = context.transpose(0, 1)
        
        rnn_input = torch.cat((embedded, context), 2)
        output, hidden = self.gru(rnn_input, last_hidden)
        
        output = self.out(output.squeeze(0))
        output = F.log_softmax(output, dim=1)
        
        return output.unsqueeze(0), hidden

class ContextualDecoderRNN(nn.Module):
    def __init__(self, embedding, hidden_size, output_size, n_layers=1, dropout=0.1):
        super(ContextualDecoderRNN, self).__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.n_layers = n_layers
        
        self.embedding = embedding
        self.embedding_dropout = nn.Dropout(dropout)
        self.context_linear = nn.Linear(hidden_size, hidden_size)
        self.context_gate = nn.Linear(hidden_size * 2, hidden_size)
        self.gru = nn.GRU(hidden_size * 2, hidden_size, n_layers,
                          dropout=(0 if n_layers == 1 else dropout))
        self.out = nn.Linear(hidden_size * 2, output_size)

    def forward(self, input_step, last_hidden, encoder_outputs):
        embedded = self.embedding(input_step)
        embedded = self.embedding_dropout(embedded)
        
        context = torch.mean(encoder_outputs, dim=0, keepdim=True)
        context = torch.tanh(self.context_linear(context))
        
        gate_input = torch.cat((last_hidden[-1].unsqueeze(0), context), dim=2)
        gate = torch.sigmoid(self.context_gate(gate_input))
        gated_context = gate * context
        
        rnn_input = torch.cat((embedded, gated_context), 2)
        rnn_output, hidden = self.gru(rnn_input, last_hidden)
        
        output_input = torch.cat((rnn_output, gated_context), 2)
        output = self.out(output_input.squeeze(0))
        output = F.log_softmax(output, dim=1)
        
        return output.unsqueeze(0), hidden

class SimpleDecoderRNN(nn.Module):
    def __init__(self, embedding, hidden_size, output_size, n_layers=1, dropout=0.1):
        super(SimpleDecoderRNN, self).__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.n_layers = n_layers
        
        self.embedding = embedding
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_size, hidden_size, n_layers,
                          dropout=(0 if n_layers == 1 else dropout))
        self.out = nn.Linear(hidden_size, output_size)

    def forward(self, input_step, last_hidden, encoder_outputs=None):
        embedded = self.embedding(input_step)
        embedded = self.dropout(embedded)
        
        rnn_output, hidden = self.gru(embedded, last_hidden)
        
        output = self.out(rnn_output.squeeze(0))
        output = F.log_softmax(output, dim=1)
        
        return output.unsqueeze(0), hidden

class GreedySearchDecoder(nn.Module):
    def __init__(self, encoder, decoder):
        super(GreedySearchDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
    
    def forward(self, input_seq, input_length, max_length=25):
        encoder_outputs, encoder_hidden = self.encoder(input_seq, input_length)
        decoder_hidden = encoder_hidden
        decoder_input = torch.ones(1, 1, device=device, dtype=torch.long) * SOS_token
        
        decoded_tokens = []
        for _ in range(max_length):
            decoder_output, decoder_hidden = self.decoder(decoder_input, decoder_hidden, encoder_outputs)
            
            _, topi = decoder_output.topk(1)
            next_token = topi.squeeze().item()
            
            decoded_tokens.append(next_token)
            
            if next_token == EOS_token:
                break
            
            decoder_input = torch.LongTensor([[next_token]]).to(device)
        
        return decoded_tokens

class Voc:
    def __init__(self, name):
        self.name = name
        self.trimmed = False
        self.word2index = {}
        self.word2count = {}
        self.index2word = {PAD_token: "PAD", SOS_token: "SOS", EOS_token: "EOS", UNK_token: "UNK"}
        self.num_words = 4

def normalizeString(s):
    s = unicodedata.normalize('NFD', s)
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    s = s.lower().strip()
    s = re.sub(r"([.!?])", r" \1", s)
    s = re.sub(r"[^a-zA-Z.!?0-9\s]+", r" ", s)
    s = re.sub(r"\s+", r" ", s).strip()
    return s

def indexesFromSentence(voc, sentence):
    indexes = []
    for word in sentence.split(' '):
        if word in voc.word2index:
            indexes.append(voc.word2index[word])
        else:
            indexes.append(UNK_token)
    indexes.append(EOS_token)
    return indexes

@st.cache_resource
def load_vocabulary():
    try:
        vocab_path = os.path.join("trained_models", "vocabulary.pth")
        if not os.path.exists(vocab_path):
            st.error(f"Vocabulary file not found: {vocab_path}")
            return None
        
        torch.serialization.add_safe_globals([Voc])
        voc = torch.load(vocab_path, map_location=device, weights_only=False)
        return voc
    except Exception as e:
        st.error(f"Error loading vocabulary: {str(e)}")
        return None

@st.cache_resource
def load_all_models(_voc):
    model_configs = {
        'Vanilla_Seq2Seq': {
            'name': 'Vanilla Seq2Seq',
            'description': 'Baseline sequence-to-sequence model without attention mechanism',
            'decoder_factory': lambda emb, hs, vs: SimpleDecoderRNN(emb, hs, vs, n_layers=1, dropout=0.1),
            'path': 'trained_models'
        },
        'Luong_General': {
            'name': 'Luong General Attention',
            'description': 'Luong attention mechanism with general scoring function',
            'decoder_factory': lambda emb, hs, vs: LuongAttnDecoderRNN('general', emb, hs, vs, n_layers=1, dropout=0.1),
            'path': 'trained_models'
        },
        'Bahdanau_Attn': {
            'name': 'Bahdanau Attention',
            'description': 'Bahdanau additive attention mechanism',
            'decoder_factory': lambda emb, hs, vs: BahdanauAttnDecoderRNN(emb, hs, vs, n_layers=1, dropout=0.1),
            'path': 'trained_models'
        },
        'Contextual_Decoder': {
            'name': 'Contextual Decoder',
            'description': 'Global context decoder with averaging and gating mechanism',
            'decoder_factory': lambda emb, hs, vs: ContextualDecoderRNN(emb, hs, vs, n_layers=1, dropout=0.1),
            'path': 'trained_models'
        }
    }
    
    loaded_models = {}
    model_status = {}
    
    for model_name, config in model_configs.items():
        try:
            model_path = os.path.join(config['path'], f"{model_name}.pth")
            if not os.path.exists(model_path):
                model_status[model_name] = f"File not found: {model_name}.pth"
                continue
            
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            
            hidden_size = 500
            
            embedding = nn.Embedding(_voc.num_words, hidden_size)
            
            encoder = EnhancedEncoderRNN(hidden_size, embedding, n_layers=1, dropout=0.1)
            encoder.load_state_dict(checkpoint['encoder_state_dict'])
            
            decoder = config['decoder_factory'](embedding, hidden_size, _voc.num_words)
            decoder.load_state_dict(checkpoint['decoder_state_dict'])
            
            encoder = encoder.to(device)
            decoder = decoder.to(device)
            encoder.eval()
            decoder.eval()
            
            class CompatibleGreedySearchDecoder(nn.Module):
                def __init__(self, encoder, decoder):
                    super(CompatibleGreedySearchDecoder, self).__init__()
                    self.encoder = encoder
                    self.decoder = decoder
                
                def forward(self, input_seq, input_length, max_length=25):
                    encoder_outputs, encoder_hidden = self.encoder(input_seq, input_length)
                    
                    if encoder_hidden.size(0) > self.decoder.n_layers:
                        decoder_hidden = encoder_hidden[:self.decoder.n_layers]
                    else:
                        decoder_hidden = encoder_hidden
                    
                    decoder_input = torch.ones(1, 1, device=device, dtype=torch.long) * SOS_token
                    
                    decoded_tokens = []
                    for _ in range(max_length):
                        try:
                            decoder_output, decoder_hidden = self.decoder(decoder_input, decoder_hidden, encoder_outputs)
                            
                            _, topi = decoder_output.topk(1)
                            next_token = topi.squeeze().item()
                            
                            decoded_tokens.append(next_token)
                            
                            if next_token == EOS_token:
                                break
                            
                            decoder_input = torch.LongTensor([[next_token]]).to(device)
                        except Exception as e:
                            break
                    
                    return decoded_tokens
            
            searcher = CompatibleGreedySearchDecoder(encoder, decoder)
            
            loaded_models[model_name] = {
                'searcher': searcher,
                'encoder': encoder,
                'decoder': decoder,
                'checkpoint': checkpoint,
                'config': config,
                'vocabulary': _voc
            }
            
            bleu_score = checkpoint.get('avg_bleu', 0)
            model_status[model_name] = f"Ready (BLEU: {bleu_score:.4f})"
                
        except Exception as e:
            model_status[model_name] = f"Error: {str(e)[:50]}..."
    
    return loaded_models, model_status

def generate_response(searcher, voc, input_sentence, max_length=25):
    try:
        input_sentence = normalizeString(input_sentence)
        
        if not input_sentence.strip():
            return "I didn't understand your question. Could you please rephrase it?"
        
        indexes_batch = [indexesFromSentence(voc, input_sentence)]
        
        if not indexes_batch[0] or len(indexes_batch[0]) == 1:
            return "I couldn't process your question. Please try using different words."
        
        lengths = torch.tensor([len(indexes) for indexes in indexes_batch])
        input_batch = torch.LongTensor(indexes_batch).transpose(0, 1)
        input_batch = input_batch.to(device)
        lengths = lengths.to("cpu")
        
        with torch.no_grad():
            tokens = searcher(input_batch, lengths, max_length)
        
        decoded_words = []
        for token in tokens:
            if hasattr(token, 'item'):
                token_val = token.item()
            else:
                token_val = token
                
            if token_val == EOS_token:
                break
            if token_val in voc.index2word:
                word = voc.index2word[token_val]
                if word not in ['PAD', 'SOS', 'EOS', 'UNK']:
                    decoded_words.append(word)
        
        if not decoded_words:
            return "I don't have enough information to answer that question."
        
        response = ' '.join(decoded_words)
        return response
        
    except Exception as e:
        return f"Error processing question: {str(e)}"

def main():
    st.markdown("""
    <div class="main-header">
        <h1>CSCK507 Natural Language Processing and Understanding</h1>
        <h2>Final Assignment - Multi-Model WikiQA Comparison</h2>
        <p>Ask one question, get responses from all models side-by-side!</p>
    </div>
    """, unsafe_allow_html=True)
    
    voc = load_vocabulary()
    if voc is None:
        st.error("Failed to load vocabulary. Please ensure the trained models are available.")
        return
    
    with st.spinner("Loading all models for comparison..."):
        loaded_models, model_status = load_all_models(voc)
    
    if not loaded_models:
        st.error("No models could be loaded. Please check your trained_models directory.")
        return
    
    st.success(f"Successfully loaded {len(loaded_models)} models for comparison!")
    
    model_names = []
    for name in loaded_models.keys():
        model_name = loaded_models[name]['config']['name']
        model_names.append(model_name)
    
    st.markdown(f"""
    <div class="status-indicator">
        <strong>Available Models:</strong> {' • '.join(model_names)}
    </div>
    """, unsafe_allow_html=True)
    
    if len(loaded_models) != 4:
        st.warning(f"Expected 4 models but only loaded {len(loaded_models)}")
        with st.expander("Model Loading Debug Info"):
            for model_name, status in model_status.items():
                if "Error" in status or "File not found" in status:
                    st.error(f"**{model_name}**: {status}")
                else:
                    st.success(f"**{model_name}**: {status}")
    
    with st.sidebar:
        st.markdown('<div class="sidebar-content">', unsafe_allow_html=True)
        st.header("System Status")
        
        st.markdown("### Loaded Models")
        for model_name, status in model_status.items():
            if "Ready" in status:
                model_display_name = loaded_models[model_name]['config']['name'] if model_name in loaded_models else model_name
                st.markdown(f'<div class="model-status status-loaded">{model_display_name}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="model-status status-error">{model_name}</div>', unsafe_allow_html=True)
        
        st.markdown("### Settings")
        max_length = st.slider("Max Response Length", 10, 50, 25)
        
        st.markdown("### System Info")
        st.markdown(f'<div class="system-info">Device: {device.type.upper()}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="system-info">Vocabulary: {voc.num_words:,} words</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="system-info">Active Models: {len(loaded_models)}</div>', unsafe_allow_html=True)
        
        if st.button("Clear Chat", type="primary", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.subheader("Ask Any Question")
    st.write("Type your question below and see how all models respond simultaneously!")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    user_input = st.chat_input("Type your question here and all models will respond...")
    
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        with st.spinner("All models are generating responses..."):
            all_responses = {}
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for idx, (model_name, model_data) in enumerate(loaded_models.items()):
                model_display_name = model_data['config']['name']
                status_text.text(f"{model_display_name} is thinking...")
                progress_bar.progress((idx + 1) / len(loaded_models))
                
                start_time = time.time()
                model_voc = model_data.get('vocabulary', voc)
                response = generate_response(model_data['searcher'], model_voc, user_input, max_length)
                response_time = time.time() - start_time
                
                all_responses[model_name] = {
                    'response': response,
                    'time': response_time
                }
            
            progress_bar.empty()
            status_text.empty()
        
        st.session_state.messages.append({
            "role": "assistant", 
            "responses": all_responses
        })
        
        st.rerun()
    
    if st.session_state.messages:
        st.markdown('<div class="conversation-header"><h3>Conversation History</h3></div>', unsafe_allow_html=True)
        
        for message_data in st.session_state.messages:
            if message_data["role"] == "user":
                st.markdown(f'<div class="chat-message user-message"><strong>You:</strong> {message_data["content"]}</div>', unsafe_allow_html=True)
            else:
                responses = message_data["responses"]
                
                num_models = len(responses)
                if num_models == 1:
                    cols = st.columns(1)
                elif num_models == 2:
                    cols = st.columns(2)
                elif num_models == 3:
                    cols = st.columns(3)
                elif num_models == 4:
                    cols = st.columns(4)
                else:
                    cols = st.columns(min(num_models, 2))
                
                for idx, (model_name, response_data) in enumerate(responses.items()):
                    col_idx = idx % len(cols)
                    with cols[col_idx]:
                        model_display_name = loaded_models[model_name]['config']['name']
                        st.markdown(f"""
                        <div class="chat-message model-response">
                            <div class="model-title">{model_display_name}</div>
                            <div class="response-text">{response_data['response']}</div>
                            <div class="response-time">{response_data['time']:.2f}s</div>
                        </div>
                        """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="footer">
        <p><strong>CSCK507 Final Assignment</strong> | Multi-Model WikiQA Comparison</p>
        <p>Compare responses from different Seq2Seq architectures side-by-side!</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()