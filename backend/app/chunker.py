import yaml
import json
import os
from typing import List, Dict, Any

def chunk_openapi(data: Dict[str, Any], file_path: str) -> List[Dict[str, str]]:
    """Chunks OpenAPI 3.0 and Swagger 2.0 specs by individual endpoint.

    Args:
        data (Dict[str, Any]): The parsed OpenAPI or Swagger specification data.
        file_path (str): The path to the source file being chunked.

    Returns:
        List[Dict[str, str]]: A list of chunk dictionaries containing text, source, endpoint, and method.
    """
    chunks = []
    info = data.get('info') if isinstance(data, dict) else None
    title = info.get('title', 'API Spec') if isinstance(info, dict) else 'API Spec'
    paths = data.get('paths') if isinstance(data, dict) else None
    if not isinstance(paths, dict):
        return []
    
    for path, methods in paths.items():
        if not isinstance(methods, dict):
            continue
        for method, details in methods.items():
            if not isinstance(method, str) or method.lower() not in ['get', 'post', 'put', 'delete', 'patch', 'options', 'head']:
                continue
            details_dict = details if isinstance(details, dict) else {}
            chunk_text = f"API Spec: {title}\nEndpoint: {method.upper()} {path}\n"
            chunk_text += f"Summary: {details_dict.get('summary', '')}\n"
            chunk_text += f"Definition: {json.dumps(details)}\n"
            
            chunks.append({
                "text": chunk_text,
                "source": os.path.basename(file_path),
                "endpoint": str(path),
                "method": method.upper()
            })
    return chunks

def chunk_postman(data: Dict[str, Any], file_path: str) -> List[Dict[str, str]]:
    """Chunks Postman collections by individual request item.

    Args:
        data (Dict[str, Any]): The parsed Postman collection data.
        file_path (str): The path to the source file being chunked.

    Returns:
        List[Dict[str, str]]: A list of chunk dictionaries containing text, source, endpoint, and method.
    """
    chunks = []
    info = data.get('info') if isinstance(data, dict) else None
    title = info.get('name', 'Postman Collection') if isinstance(info, dict) else 'Postman Collection'
    items = data.get('item') if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get('name', 'Request')
        req = item.get('request')
        if not isinstance(req, dict):
            req = {}
        method = req.get('method', 'GET')
        if not isinstance(method, str):
            method = 'GET'
        
        url_obj = req.get('url', {})
        url = url_obj.get('raw', '') if isinstance(url_obj, dict) else str(url_obj)
            
        chunk_text = f"API Spec: {title}\nRequest Name: {name}\n"
        chunk_text += f"Endpoint: {method.upper()} {url}\n"
        chunk_text += f"Headers: {json.dumps(req.get('header', []))}\n"
        chunk_text += f"Body Definition: {json.dumps(req.get('body', {}))}\n"
        
        chunks.append({
            "text": chunk_text,
            "source": os.path.basename(file_path),
            "endpoint": url,
            "method": method.upper()
        })
    return chunks

def chunk_markdown(text: str, file_path: str) -> List[Dict[str, str]]:
    """Chunks Markdown documentation semantically by Header (H2).

    Args:
        text (str): The raw text content of the Markdown file.
        file_path (str): The path to the source file being chunked.

    Returns:
        List[Dict[str, str]]: A list of chunk dictionaries containing text, source, endpoint, and method.
    """
    chunks = []
    if not text or not isinstance(text, str):
        return chunks
    sections = text.split('\n## ')
    title = sections[0].replace('# ', '').strip() if sections else 'Documentation'
    
    for section in sections[1:]:
        lines = section.split('\n')
        header = lines[0].strip()
        body = '\n'.join(lines[1:]).strip()
        
        chunk_text = f"Documentation: {title}\nSection: {header}\n\n{body}"
        chunks.append({
            "text": chunk_text,
            "source": os.path.basename(file_path),
            "endpoint": header,
            "method": "DOC"
        })
    return chunks

def chunk_file(file_path: str) -> List[Dict[str, str]]:
    """Intelligent router that determines the parsing strategy based on file type and schema.

    Args:
        file_path (str): The path to the file to be parsed and chunked.

    Returns:
        List[Dict[str, str]]: A list of chunk dictionaries generated from the file content.
    """
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return []
        
    print(f"Parsing spec: {file_path}")
    
    # 1. Markdown documents
    if file_path.endswith('.md'):
        with open(file_path, 'r', encoding='utf-8') as f:
            return chunk_markdown(f.read(), file_path)
            
    # 2. Parse JSON/YAML
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            if file_path.endswith(('.yaml', '.yml')):
                data = yaml.safe_load(f)
            else:
                data = json.load(f)
    except Exception as e:
        print(f"Failed to parse {file_path}: {e}")
        return []
        
    if not isinstance(data, dict):
        return []
        
    # 3. Route based on schema signature
    if 'openapi' in data or 'swagger' in data or 'paths' in data:
        return chunk_openapi(data, file_path)
    elif 'info' in data and 'item' in data:
        return chunk_postman(data, file_path)
    else:
        print(f"Warning: Unknown format for {file_path}. Skipping.")
        return []
