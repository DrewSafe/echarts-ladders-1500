"""Small auditable Chat Completions client; no keys in files, logs, or cache."""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class LLMError(RuntimeError):
    def __init__(self, message, diagnostic=None):
        super().__init__(message)
        self.diagnostic = diagnostic


def http_error_diagnostic(error, secrets=()):
    """Read a bounded JSON error; emit selected, redacted fields, never raw bodies."""
    def clean(value):
        if not isinstance(value, (str, int)):
            return None
        text = str(value)
        for secret in secrets:
            if secret:
                text = text.replace(secret, '[REDACTED_KEY]')
        text = re.sub(r'(?i)\b(?:xai|sk)-(?:[A-Za-z0-9_.*-]+)', '[REDACTED_KEY]', text)
        text = re.sub(r'(?i)\bBearer\s+[^\s,;"\x27]+', 'Bearer [REDACTED_KEY]', text)
        # An error may contain a masked key or an account/team identifier.
        text = re.sub(r'(?i)(api[ _-]?key\s+(?:provided|supplied)\s*[:=]\s*)[^\s,;]+', r'\1[REDACTED_KEY]', text)
        text = re.sub(r'(?i)\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b', '[REDACTED_ID]', text)
        text = re.sub(r'(?i)https?://\S+', '[URL omitted]', text)
        text = re.sub(r'\b[^\s@]+@[^\s@]+\.[^\s@]+\b', '[REDACTED_EMAIL]', text)
        text = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', text)
        text = ''.join(c if c.isprintable() else ' ' for c in text)
        return ' '.join(text.split())[:900]

    try:
        body = error.read(16385)
        if len(body) > 16384:
            return 'error response exceeded diagnostic limit; body omitted'
        raw = json.loads(body)
    except (OSError, ValueError, TypeError):
        return 'non-JSON/unreadable error response; body omitted'
    if not isinstance(raw, dict):
        return 'unrecognized error response; body omitted'
    detail = raw.get('error', raw)
    if isinstance(detail, str):
        # xAI also uses {"code": "...", "error": "..."}.
        fields = {'code': raw.get('code'), 'message': detail}
    elif isinstance(detail, dict):
        fields = {name: detail.get(name) for name in ('type', 'code', 'param', 'message')}
    else:
        fields = {}
    selected = {name: clean(value) for name, value in fields.items() if isinstance(value, (str, int))}
    return json.dumps(selected, ensure_ascii=False) if selected else 'no recognized error fields; body omitted'


def transport_diagnostic(error):
    """Report only fixed labels/numeric codes, never exception text or credentials."""
    reason = getattr(error, 'reason', error)
    if isinstance(reason, ssl.SSLCertVerificationError):
        category = 'TLS certificate verification failed'
    elif isinstance(reason, ssl.SSLError):
        category = 'TLS handshake failed'
    elif isinstance(reason, socket.gaierror):
        category = 'DNS resolution failed'
    elif isinstance(reason, (TimeoutError, socket.timeout)):
        category = 'connection/read timed out'
    elif isinstance(reason, ConnectionRefusedError):
        category = 'connection refused; check proxy service/port'
    elif isinstance(reason, PermissionError):
        category = 'socket access denied; check firewall or execution sandbox'
    elif isinstance(error, ValueError):
        category = 'response JSON decoding failed'
    else:
        category = 'connection failed; check network/proxy/TLS'
    codes = [f'{name}={value}' for name in ('errno', 'winerror')
             if isinstance((value := getattr(reason, name, None)), int)]
    return category + (('; ' + ', '.join(codes)) if codes else '')


def validate_schema(value, schema, path='$'):
    """Validate only the explicitly supported fixed-schema subset; fail on extensions."""
    supported={'type','properties','required','additionalProperties','items','enum','description','title'}
    if set(schema)-supported:
        raise LLMError(f'{path}: unsupported schema keyword')
    kind = schema.get('type')
    if kind not in ('object','array','string'):
        raise LLMError(f'{path}: unsupported schema type')
    if kind == 'object':
        if not isinstance(value, dict):
            raise LLMError(f'{path}: expected object')
        missing = set(schema.get('required', [])) - set(value)
        extra = set(value) - set(schema.get('properties', {}))
        if missing or (extra and schema.get('additionalProperties') is False):
            raise LLMError(f'{path}: missing or extra schema keys')
        for key, item in value.items():
            if key in schema.get('properties', {}):
                validate_schema(item, schema['properties'][key], path + '.' + key)
    elif kind == 'array':
        if not isinstance(value, list):
            raise LLMError(f'{path}: expected array')
        for item in value:
            validate_schema(item, schema['items'], path + '[]')
    elif kind == 'string' and not isinstance(value, str):
        raise LLMError(f'{path}: expected string')
    if 'enum' in schema and value not in schema['enum']:
        raise LLMError(f'{path}: enum violation')


class Client:
    def __init__(self, provider, config_path=Path('configs/models.json'), cache_dir=Path('results/llm_cache')):
        config = json.loads(Path(config_path).read_text(encoding='utf-8'))
        self.provider = provider
        self.config = config['providers'][provider]
        extra=self.config.get('extra_body',{})
        if not isinstance(extra,dict) or set(extra)&{'model','messages','response_format','temperature','max_tokens','max_completion_tokens','stream'}:
            raise LLMError('extra_body cannot override fixed model, prompt, schema, decoding limits or streaming contract')
        self.cache_dir = Path(cache_dir)
        url = urllib.parse.urlparse(self.config['base_url'])
        if url.scheme != 'https' and not (url.scheme == 'http' and url.hostname in ('localhost', '127.0.0.1', '::1')):
            raise LLMError('Non-local model endpoints must use HTTPS')

    def preflight(self):
        name = self.config.get('api_key_env')
        if name and not os.environ.get(name):
            raise LLMError(f'Missing environment variable {name}; no request sent')

    def request_identity(self, messages, schema, name='visualization_output', max_tokens=2048):
        if self.config.get('strip_qwen_no_think'):
            # This is a Qwen-specific prompt marker, not an xAI reasoning control.
            messages = [{**message, 'content': message['content'].replace('/no_think', '').rstrip()}
                        if message.get('role') == 'system' and isinstance(message.get('content'), str)
                        else message for message in messages]
        payload = {
            'model': self.config['model'], 'messages': messages,
            'temperature': self.config['temperature'],
            self.config.get('max_tokens_field', 'max_tokens'): max_tokens,
            'response_format': {'type': 'json_schema', 'json_schema': {'name': name, 'strict': True, 'schema': schema}},
            **self.config.get('extra_body', {}),
        }
        identity = {'endpoint': self.config['base_url'], 'provider': self.provider, 'payload': payload}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        return payload, key

    def complete(self, messages, schema, name='visualization_output', max_tokens=2048):
        self.preflight()
        payload, key = self.request_identity(messages, schema, name, max_tokens)
        path = self.cache_dir / (key + '.json')
        if path.exists():
            cached = json.loads(path.read_text(encoding='utf-8'))
            validate_schema(cached['parsed'], schema)
            return {**cached, 'cache_hit': True}
        headers = {'Content-Type': 'application/json'}
        key_env = self.config.get('api_key_env')
        if key_env:
            headers['Authorization'] = 'Bearer ' + os.environ[key_env]
        request = urllib.request.Request(self.config['base_url'].rstrip('/') + '/chat/completions',
                                         data=json.dumps(payload).encode(), headers=headers)
        url = urllib.parse.urlparse(self.config['base_url'])
        # Local model traffic must not be routed through a system proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if url.hostname in ('127.0.0.1','localhost','::1') else urllib.request.build_opener()
        started = time.time()
        try:
            with opener.open(request, timeout=self.config.get('timeout_seconds', 180)) as response:
                raw = json.load(response)
        except urllib.error.HTTPError as e:
            diagnostic = http_error_diagnostic(e, (os.environ.get(key_env, '') if key_env else '',))
            raise LLMError(f'Provider HTTP {e.code}; {diagnostic}; no automatic retry') from e
        except (OSError, ValueError) as e:
            raise LLMError(f'Provider transport/JSON failure: {transport_diagnostic(e)}; no automatic retry') from e
        choices = raw.get('choices') if isinstance(raw,dict) else None
        if not isinstance(choices,list) or not choices or not isinstance(choices[0],dict):
            raise LLMError('Provider returned no valid choice')
        choice = choices[0]
        message = choice.get('message', {})
        if not isinstance(message,dict):
            raise LLMError('Provider returned no valid message')
        if message.get('refusal') or choice.get('finish_reason') not in ('stop',):
            raise LLMError(f'Incomplete/refused response: {choice.get("finish_reason")}')
        text = message.get('content')
        if not isinstance(text, str):
            raise LLMError('Provider returned no text content')
        try:
            parsed = json.loads(text)
        except ValueError as e:
            # Preserve reproducibility metadata, never the potentially sensitive model text.
            diagnostic = {
                'failure_stage': 'outer_response_json',
                'content_chars': len(text),
                'content_sha256': hashlib.sha256(text.encode()).hexdigest(),
                'json_error_position': e.pos if isinstance(e, json.JSONDecodeError) else None,
                'finish_reason': choice.get('finish_reason'),
                'latency_seconds': time.time() - started,
                'model_returned': raw.get('model'),
                'response_id': raw.get('id'),
                'system_fingerprint': raw.get('system_fingerprint'),
                'usage': raw.get('usage'),
                'request_hash': key,
            }
            raise LLMError('Output was not JSON; no silent repair', diagnostic) from e
        validate_schema(parsed, schema)
        result = {
            'request_hash': key, 'provider': self.provider, 'model_requested': self.config['model'],
            'model_returned': raw.get('model'), 'response_id': raw.get('id'),
            'system_fingerprint': raw.get('system_fingerprint'), 'usage': raw.get('usage'),
            'latency_seconds': time.time()-started, 'finish_reason': choice.get('finish_reason'),
            'content': text, 'parsed': parsed, 'cache_hit': False,
            'schema_sha256': hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest(),
        }
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        return result
