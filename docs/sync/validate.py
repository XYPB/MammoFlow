"""Cheap, read-only validation of the workspace snapshot; no model code is imported."""
from pathlib import Path
import ast
import hashlib
import json
import re
import subprocess
import urllib.parse

ROOT = Path(__file__).resolve().parents[2]


def validate():
    inventory = json.loads((ROOT/'docs/sync/workspace-inventory.json').read_text())
    tracked = set(subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', '-z']).decode().split('\0')) - {''}
    errors = []
    hashes = 0
    for item in inventory:
        if item['disposition'] != 'exported':
            continue
        dest = item['destination']
        if dest not in tracked or not (ROOT/dest).is_file():
            errors.append('Missing export: '+dest)
        if 'export_sha256' in item:
            hashes += 1
            if hashlib.sha256((ROOT/dest).read_bytes()).hexdigest() != item['export_sha256']:
                errors.append('Artifact identity mismatch: '+dest)
    links, tex_refs, syntax = 0, 0, 0
    secret_patterns = [
        r'hf_[A-Za-z0-9]{20,}', r'gh[pousr]_[A-Za-z0-9]{20,}',
        r'github_pat_[A-Za-z0-9_]{20,}', r'AKIA[0-9A-Z]{16}',
        r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
        r'https?://[^\s/:]+:[^\s/@]+@',
    ]
    for name in sorted(tracked):
        p = ROOT/name
        if p.suffix == '.pdf':
            text = subprocess.check_output(['pdftotext', str(p), '-']).decode()
        else:
            try: text = p.read_text()
            except UnicodeDecodeError: continue
        if any(re.search(pat, text) for pat in secret_patterns):
            errors.append('Credential pattern: '+name)
        if p.suffix == '.py':
            ast.parse(text, filename=name)
            syntax += 1
        if p.suffix == '.md':
            for target in re.findall(r'\]\(([^)]+)\)', text):
                if target.startswith(('http:', 'https:', 'mailto:', '#')): continue
                target = urllib.parse.unquote(target.split('#')[0])
                links += 1
                if not (p.parent/target).exists(): errors.append(f'Broken link: {name} -> {target}')
        if p.suffix == '.html':
            for target in re.findall(r'(?:src|href)=["\']([^"\']+)["\']', text):
                if target.startswith(('http:', 'https:', 'mailto:', '#', 'data:')): continue
                links += 1
                if not (p.parent/target).exists(): errors.append(f'Broken HTML asset: {name} -> {target}')
        if p.suffix == '.tex':
            # TeX inputs/graphics are relative to main.tex, including nested floats.
            texroot = p.parent
            while not (texroot/'main.tex').exists() and texroot != ROOT:
                texroot = texroot.parent
            for command, target in re.findall(r'\\(input|includegraphics|bibliography|bibliographystyle)(?:\[[^\]]*\])?\{([^}]+)\}', text):
                extensions = {'input':['','.tex'], 'includegraphics':['','.pdf','.png','.jpg'],
                              'bibliography':['','.bib'], 'bibliographystyle':['','.bst']}[command]
                tex_refs += 1
                if not any((texroot/(target+ext)).exists() for ext in extensions):
                    errors.append(f'Missing TeX input: {name} -> {target}')
        if p.suffix == '.ipynb':
            n = json.loads(text)
            if any(c.get('outputs') or c.get('attachments') for c in n['cells']):
                errors.append('Unreviewed notebook outputs: '+name)
    output_inventory = json.loads((ROOT/'docs/sync/notebook-output-inventory.json').read_text())
    retained = [json.loads(l) for l in (ROOT/'docs/sync/notebook-text-outputs.jsonl').read_text().splitlines()]
    key = lambda r: (r['notebook'],r['cell_index'],r['output_index'])
    if {key(r) for r in retained} != {key(r) for r in output_inventory if 'text_evidence' in r}:
        errors.append('Notebook evidence accounting mismatch')
    result = {'status':'pass' if not errors else 'fail', 'errors':errors,
              'inventory_files':len(inventory), 'exported_files':sum(r['disposition']=='exported' for r in inventory),
              'omitted_files':sum(r['disposition']=='omitted' for r in inventory),
              'artifact_checksums_verified':hashes, 'local_doc_links_and_html_assets_checked':links,
              'tex_input_references_checked':tex_refs, 'python_files_syntax_checked':syntax,
              'notebook_outputs_inventoried':len(output_inventory), 'notebook_text_records_retained':len(retained),
              'credential_pattern_scan':'tracked UTF-8 text plus extracted PDF text; no values printed',
              'experiments_executed':False,
              'limitations':['Pattern-based secret detection is not proof of absence.',
                            'External web links not revalidated; historical references preserved.',
                            'Remote datasets, weights and cluster status not accessible for verification.']}
    print(json.dumps(result,indent=2))
    return not errors


if __name__ == '__main__':
    raise SystemExit(0 if validate() else 1)
