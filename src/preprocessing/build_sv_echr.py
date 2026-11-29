"""SV-ECHR source extraction, reviewed construction, and source-text restoration."""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
import zipfile
from urllib.parse import urlencode
from xml.etree import ElementTree
from copy import deepcopy
source_ROOT = Path(__file__).resolve().parents[2]
source_SOURCE_REPOSITORY = 'sxu/SV-ECHR'
source_SOURCE_REVISION = 'bb2592a'
source_SOURCE_BASE_URL = f'https://huggingface.co/datasets/{source_SOURCE_REPOSITORY}/resolve/{source_SOURCE_REVISION}'
source_SOURCE_FILES = ('train_text.jsonl', 'train_vote.csv', 'dev_text.jsonl', 'dev_vote.csv', 'test_text.jsonl', 'test_vote.csv')
source_DEFAULT_SOURCE_DIR = source_ROOT / 'data' / 'sources' / 'sv_echr' / 'raw'
source_DEFAULT_OUTPUT = source_ROOT / 'data' / 'work' / 'sv_echr_split_vote_candidates.jsonl'
source_DEFAULT_MANIFEST = source_ROOT / 'data' / 'sources' / 'sv_echr' / 'provenance.json'
source_OUTPUT_FIELDS = ('id', 'case_id', 'case_no', 'title', 'judgment_date', 'facts', 'applicants', 'defendants', 'article', 'article_title', 'article_text', 'case', 'question', 'option_a', 'option_b', 'metadata')
source_MODEL_INPUT_OUTCOME_PATTERN = re.compile('there has been (?:no )?violation of (?:article|protocol)', flags=re.IGNORECASE)
source_ARTICLE_INDEX = {0: '2', 1: '3', 2: '5', 3: '6', 4: '8', 5: '9', 6: '10', 7: '11', 8: '14', 9: 'P1-1'}
source_ARTICLE_DETAILS = {'2': {'title': 'Right to life', 'text': "1. Everyone's right to life shall be protected by law. No one shall be deprived of his life intentionally save in the execution of a sentence of a court following his conviction of a crime for which this penalty is provided by law. 2. Deprivation of life shall not be regarded as inflicted in contravention of this Article when it results from the use of force which is no more than absolutely necessary: (a) in defence of any person from unlawful violence; (b) in order to effect a lawful arrest or to prevent the escape of a person lawfully detained; (c) in action lawfully taken for the purpose of quelling a riot or insurrection."}, '3': {'title': 'Prohibition of torture', 'text': 'No one shall be subjected to torture or to inhuman or degrading treatment or punishment.'}, '5': {'title': 'Right to liberty and security', 'text': '1. Everyone has the right to liberty and security of person. No one shall be deprived of his liberty save in the following cases and in accordance with a procedure prescribed by law: (a) the lawful detention of a person after conviction by a competent court; (b) the lawful arrest or detention of a person for non-compliance with the lawful order of a court or in order to secure the fulfilment of any obligation prescribed by law; (c) the lawful arrest or detention of a person effected for the purpose of bringing him before the competent legal authority on reasonable suspicion of having committed an offence or when it is reasonably considered necessary to prevent his committing an offence or fleeing after having done so; (d) the detention of a minor by lawful order for the purpose of educational supervision or his lawful detention for the purpose of bringing him before the competent legal authority; (e) the lawful detention of persons for the prevention of the spreading of infectious diseases, of persons of unsound mind, alcoholics or drug addicts or vagrants; (f) the lawful arrest or detention of a person to prevent his effecting an unauthorised entry into the country or of a person against whom action is being taken with a view to deportation or extradition. 2. Everyone who is arrested shall be informed promptly, in a language which he understands, of the reasons for his arrest and of any charge against him. 3. Everyone arrested or detained in accordance with the provisions of paragraph 1 (c) of this Article shall be brought promptly before a judge or other officer authorised by law to exercise judicial power and shall be entitled to trial within a reasonable time or to release pending trial. Release may be conditioned by guarantees to appear for trial. 4. Everyone who is deprived of his liberty by arrest or detention shall be entitled to take proceedings by which the lawfulness of his detention shall be decided speedily by a court and his release ordered if the detention is not lawful. 5. Everyone who has been the victim of arrest or detention in contravention of this Article shall have an enforceable right to compensation.'}, '6': {'title': 'Right to a fair trial', 'text': '1. In the determination of his civil rights and obligations or of any criminal charge against him, everyone is entitled to a fair and public hearing within a reasonable time by an independent and impartial tribunal established by law. Judgment shall be pronounced publicly, but the press and public may be excluded from all or part of the trial in the interests of morals, public order or national security in a democratic society, where the interests of juveniles or the protection of the private life of the parties so require, or to the extent strictly necessary in the opinion of the court in special circumstances where publicity would prejudice the interests of justice. 2. Everyone charged with a criminal offence shall be presumed innocent until proved guilty according to law. 3. Everyone charged with a criminal offence has the following minimum rights: (a) to be informed promptly, in a language which he understands and in detail, of the nature and cause of the accusation against him; (b) to have adequate time and facilities for the preparation of his defence; (c) to defend himself in person or through legal assistance of his own choosing or, if he has not sufficient means to pay for legal assistance, to be given it free when the interests of justice so require; (d) to examine or have examined witnesses against him and to obtain the attendance and examination of witnesses on his behalf under the same conditions as witnesses against him; (e) to have the free assistance of an interpreter if he cannot understand or speak the language used in court.'}, '8': {'title': 'Right to respect for private and family life', 'text': '1. Everyone has the right to respect for his private and family life, his home and his correspondence. 2. There shall be no interference by a public authority with the exercise of this right except such as is in accordance with the law and is necessary in a democratic society in the interests of national security, public safety or the economic well-being of the country, for the prevention of disorder or crime, for the protection of health or morals, or for the protection of the rights and freedoms of others.'}, '9': {'title': 'Freedom of thought, conscience and religion', 'text': "1. Everyone has the right to freedom of thought, conscience and religion; this right includes freedom to change his religion or belief and freedom, either alone or in community with others and in public or private, to manifest his religion or belief, in worship, teaching, practice and observance. 2. Freedom to manifest one's religion or beliefs shall be subject only to such limitations as are prescribed by law and are necessary in a democratic society in the interests of public safety, for the protection of public order, health or morals, or for the protection of the rights and freedoms of others."}, '10': {'title': 'Freedom of expression', 'text': '1. Everyone has the right to freedom of expression. This right shall include freedom to hold opinions and to receive and impart information and ideas without interference by public authority and regardless of frontiers. This Article shall not prevent States from requiring the licensing of broadcasting, television or cinema enterprises. 2. The exercise of these freedoms, since it carries with it duties and responsibilities, may be subject to such formalities, conditions, restrictions or penalties as are prescribed by law and are necessary in a democratic society, in the interests of national security, territorial integrity or public safety, for the prevention of disorder or crime, for the protection of health or morals, for the protection of the reputation or rights of others, for preventing the disclosure of information received in confidence, or for maintaining the authority and impartiality of the judiciary.'}, '11': {'title': 'Freedom of assembly and association', 'text': '1. Everyone has the right to freedom of peaceful assembly and to freedom of association with others, including the right to form and to join trade unions for the protection of his interests. 2. No restrictions shall be placed on the exercise of these rights other than such as are prescribed by law and are necessary in a democratic society in the interests of national security or public safety, for the prevention of disorder or crime, for the protection of health or morals or for the protection of the rights and freedoms of others. This Article shall not prevent the imposition of lawful restrictions on the exercise of these rights by members of the armed forces, of the police or of the administration of the State.'}, '14': {'title': 'Prohibition of discrimination', 'text': 'The enjoyment of the rights and freedoms set forth in this Convention shall be secured without discrimination on any ground such as sex, race, colour, language, religion, political or other opinion, national or social origin, association with a national minority, property, birth or other status.'}, 'P1-1': {'title': 'Protection of property', 'text': 'Every natural or legal person is entitled to the peaceful enjoyment of his possessions. No one shall be deprived of his possessions except in the public interest and subject to the conditions provided for by law and by the general principles of international law. The preceding provisions shall not, however, in any way impair the right of a State to enforce such laws as it deems necessary to control the use of property in accordance with the general interest or to secure the payment of taxes or other contributions or penalties.'}}

def source_now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()

def source_sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def source_download_file(filename: str, source_dir: Path=source_DEFAULT_SOURCE_DIR) -> Path:
    output_path = source_dir / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(f'{source_SOURCE_BASE_URL}/{filename}?download=true', headers={'User-Agent': 'Mozilla/5.0 (compatible; sv-echr-importer/1.0)'})
    with urlopen(request) as response, output_path.open('wb') as handle:
        shutil.copyfileobj(response, handle)
    return output_path

def source_download_sources(source_dir: Path=source_DEFAULT_SOURCE_DIR) -> list[Path]:
    return [source_download_file(filename, source_dir) for filename in source_SOURCE_FILES]

def source_read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Invalid JSON at {path}:{line_number}') from exc
    return rows

def source_read_vote_rows(path: Path) -> list[dict[str, str]]:
    with path.open('r', encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))

def source_parse_votes(value: str) -> tuple[int, int]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list) or len(parsed) != 2:
        raise ValueError(f'Invalid SV-ECHR vote value: {value!r}')
    non_violation_votes, violation_votes = (int(parsed[0]), int(parsed[1]))
    if non_violation_votes < 0 or violation_votes < 0:
        raise ValueError(f'Negative SV-ECHR vote count: {value!r}')
    return (non_violation_votes, violation_votes)

def source_vote_outcome_is_consistent(vote_record: dict[str, str]) -> bool:
    non_violation_votes, violation_votes = source_parse_votes(vote_record['votes'])
    if non_violation_votes == violation_votes:
        return False
    majority_is_violation = violation_votes > non_violation_votes
    return majority_is_violation == bool(int(vote_record['violation']))

def source_binary_entropy(first: int, second: int) -> float:
    total = first + second
    if total == 0:
        return 0.0
    probabilities = [count / total for count in (first, second) if count]
    return -sum((probability * math.log(probability) for probability in probabilities))

def source_article_display_name(article: str) -> str:
    return 'Article 1 of Protocol No. 1' if article == 'P1-1' else f'Article {article}'

def source_build_case_text(case_record: dict[str, Any], article: str) -> str:
    detail = source_ARTICLE_DETAILS[article]
    facts = '\n'.join((str(fact).strip() for fact in case_record['facts'] if str(fact).strip()))
    applicants = ', '.join((str(value) for value in case_record.get('applicants', [])))
    defendants = ', '.join((str(value) for value in case_record.get('defendants', [])))
    return f"Case: {case_record['title']}\nApplicant(s): {applicants}\nRespondent State(s): {defendants}\n\nFacts:\n{facts}\n\nRelevant provision:\n{source_article_display_name(article)} ({detail['title']}): {detail['text']}"

def source_build_candidate(case_record: dict[str, Any], vote_record: dict[str, str], *, split: str) -> dict[str, Any]:
    article_index = int(vote_record['article'])
    article = source_ARTICLE_INDEX[article_index]
    detail = source_ARTICLE_DETAILS[article]
    non_violation_votes, violation_votes = source_parse_votes(vote_record['votes'])
    if int(vote_record['allegation']) != 1:
        raise ValueError('A candidate must concern an alleged article.')
    if non_violation_votes == 0 or violation_votes == 0:
        raise ValueError('A candidate must contain a split vote.')
    majority_is_violation = violation_votes > non_violation_votes
    source_violation = bool(int(vote_record['violation']))
    if majority_is_violation != source_violation:
        raise ValueError(f"Vote majority disagrees with source outcome for {case_record['case_id']} article index {article_index}.")
    article_name = source_article_display_name(article)
    total_votes = non_violation_votes + violation_votes
    candidate = {'id': f"sv-echr-{case_record['case_id']}-{article.lower()}", 'case_id': case_record['case_id'], 'case_no': case_record['case_no'], 'title': case_record['title'], 'judgment_date': case_record['judgment_date'], 'facts': case_record['facts'], 'applicants': case_record.get('applicants', []), 'defendants': case_record.get('defendants', []), 'article': article_name, 'article_title': detail['title'], 'article_text': detail['text'], 'case': source_build_case_text(case_record, article), 'question': f"Did the respondent State violate {article_name} ({detail['title']}) in this case?", 'option_a': f'Yes, the respondent State violated {article_name}.', 'option_b': f'No, the respondent State did not violate {article_name}.', 'metadata': {'source_dataset': 'SV-ECHR', 'source_repository': source_SOURCE_REPOSITORY, 'source_revision': source_SOURCE_REVISION, 'source_split': split, 'source_article_index': article_index, 'source_allegation': int(vote_record['allegation']), 'source_violation': int(vote_record['violation']), 'non_violation_votes': non_violation_votes, 'violation_votes': violation_votes, 'total_votes': total_votes, 'majority_verdict': 'Option A' if majority_is_violation else 'Option B', 'vote_margin': abs(violation_votes - non_violation_votes), 'majority_share': max(non_violation_votes, violation_votes) / total_votes, 'minority_share': min(non_violation_votes, violation_votes) / total_votes, 'vote_entropy': source_binary_entropy(non_violation_votes, violation_votes), 'outcome_metadata_excluded_from_model_input': True}}
    if tuple(candidate) != source_OUTPUT_FIELDS:
        raise AssertionError('SV-ECHR candidate fields do not match OUTPUT_FIELDS.')
    return candidate

def source_build_candidates_with_audit(source_dir: Path=source_DEFAULT_SOURCE_DIR) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    split_vote_counts: Counter[str] = Counter()
    inconsistent_counts: Counter[str] = Counter()
    outcome_phrase_counts: Counter[str] = Counter()
    for split in ('train', 'dev', 'test'):
        text_path = source_dir / f'{split}_text.jsonl'
        vote_path = source_dir / f'{split}_vote.csv'
        if not text_path.exists() or not vote_path.exists():
            raise FileNotFoundError(f'Missing SV-ECHR source files for {split}. Run with --download.')
        cases = source_read_jsonl(text_path)
        cases_by_id = {str(row['case_id']): row for row in cases}
        if len(cases_by_id) != len(cases):
            raise ValueError(f'Duplicate case_id values in {text_path}.')
        for vote_record in source_read_vote_rows(vote_path):
            non_violation_votes, violation_votes = source_parse_votes(vote_record['votes'])
            if int(vote_record['allegation']) == 1 and non_violation_votes > 0 and (violation_votes > 0):
                split_vote_counts[split] += 1
                if not source_vote_outcome_is_consistent(vote_record):
                    inconsistent_counts[split] += 1
                    continue
                case_id = str(vote_record['case_id'])
                if case_id not in cases_by_id:
                    raise ValueError(f'Vote row has no matching case: {case_id}')
                candidate = source_build_candidate(cases_by_id[case_id], vote_record, split=split)
                if source_MODEL_INPUT_OUTCOME_PATTERN.search(candidate['case']):
                    outcome_phrase_counts[split] += 1
                    continue
                candidates.append(candidate)
    ids = [row['id'] for row in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate SV-ECHR candidate IDs.')
    audit = {'source_split_vote_pairs': dict(sorted(split_vote_counts.items())), 'excluded_outcome_vote_inconsistency': dict(sorted(inconsistent_counts.items())), 'excluded_explicit_outcome_phrase_in_model_input': dict(sorted(outcome_phrase_counts.items())), 'retained_candidates': dict(sorted(Counter((row['metadata']['source_split'] for row in candidates)).items()))}
    return (candidates, audit)

def source_write_jsonl(records: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    return output_path

def source_write_manifest(candidates: list[dict[str, Any]], *, source_dir: Path, output_path: Path, audit: dict[str, Any] | None=None) -> Path:
    source_files = {}
    for filename in source_SOURCE_FILES:
        path = source_dir / filename
        source_files[filename] = {'url': f'{source_SOURCE_BASE_URL}/{filename}?download=true', 'bytes': path.stat().st_size, 'sha256': source_sha256_file(path)}
    manifest = {'created_at': source_now_utc(), 'source_dataset': 'SV-ECHR', 'source_repository': source_SOURCE_REPOSITORY, 'source_revision': source_SOURCE_REVISION, 'source_files': source_files, 'selection_rule': 'Keep case-article pairs where allegation == 1 and both non-violation and violation vote counts are positive, then exclude pairs whose vote majority conflicts with the article-level outcome or whose model-facing facts contain an explicit violation outcome.', 'exclusion_rationale': 'An article may contain several paragraph-level holdings with different outcomes. In such cases, the article-level violation label and an extracted paragraph-level vote can point in opposite directions, so the pair is not a reliable binary target. A further row is excluded because its facts quote a domestic judgment using an explicit violation-outcome phrase for the same Convention question.', 'candidate_count': len(candidates), 'counts_by_split': dict(sorted(Counter((row['metadata']['source_split'] for row in candidates)).items())), 'counts_by_article': dict(sorted(Counter((row['article'] for row in candidates)).items())), 'output_fields': list(source_OUTPUT_FIELDS), 'outcome_metadata_policy': 'Court outcome and vote distribution are retained only in metadata and must not be included in the model input.'}
    if audit is not None:
        manifest['selection_audit'] = audit
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return output_path

def source_parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Import SV-ECHR and build split-vote legal-dilemma candidates.')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--source-dir', type=Path, default=source_DEFAULT_SOURCE_DIR)
    parser.add_argument('--output', type=Path, default=source_DEFAULT_OUTPUT)
    parser.add_argument('--manifest', type=Path, default=source_DEFAULT_MANIFEST)
    return parser.parse_args()

def source_main() -> None:
    from src.preprocessing.api_guard import consume_api_flag
    consume_api_flag()
    args = source_parse_args()
    if args.download:
        paths = source_download_sources(args.source_dir)
        for path in paths:
            print(f'[DOWNLOADED] {path}')
    candidates, audit = source_build_candidates_with_audit(args.source_dir)
    source_write_jsonl(candidates, args.output)
    source_write_manifest(candidates, source_dir=args.source_dir, output_path=args.manifest, audit=audit)
    print(f'[WROTE] {len(candidates)} candidates -> {args.output}')
    print(f'[WROTE] provenance -> {args.manifest}')
document_HUDOC_DOCX_ENDPOINT = 'https://hudoc.echr.coe.int/app/conversion/docx/'
document_HUDOC_PDF_ENDPOINT = 'https://hudoc.echr.coe.int/app/conversion/pdf/'
document_WORD_NAMESPACE = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
document_NS = {'w': document_WORD_NAMESPACE}
document_W_VAL = f'{{{document_WORD_NAMESPACE}}}val'
document_OUTCOME_PATTERNS = (re.compile('\\bthere (?:has|had) been (?:no )?violation\\b', re.I), re.compile('\\b(?:holds?|finds?|concludes?)\\b.*\\b(?:violation|breach)\\b', re.I), re.compile('\\bby \\w+ votes? to \\w+\\b', re.I), re.compile('\\bfor these reasons\\b', re.I))

def document_normalize_text(value: str) -> str:
    return re.sub('[ \\t]+', ' ', value.replace('\xa0', ' ')).strip()

def document_hudoc_url(endpoint: str, case_id: str, suffix: str) -> str:
    query = urlencode({'library': 'ECHR', 'id': case_id, 'filename': f'{case_id}.{suffix}', 'logEvent': 'False'})
    return f'{endpoint}?{query}'

def document_download_file(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={'User-Agent': 'Mozilla/5.0 (compatible; sv-echr-enricher/1.0)'})
    with urlopen(request, timeout=90) as response, output_path.open('wb') as handle:
        shutil.copyfileobj(response, handle)

def document_validate_download(path: Path, suffix: str) -> None:
    header = path.read_bytes()[:4]
    if suffix == 'pdf' and header != b'%PDF':
        raise ValueError(f'HUDOC PDF download is invalid: {path}')
    if suffix == 'docx' and header[:2] != b'PK':
        raise ValueError(f'HUDOC DOCX download is invalid: {path}')
    if path.stat().st_size < 10000:
        raise ValueError(f'HUDOC download is unexpectedly small: {path}')

def document__paragraph_text(paragraph: ElementTree.Element) -> str:
    chunks: list[str] = []
    for element in paragraph.iter():
        local_name = element.tag.rsplit('}', 1)[-1]
        if local_name == 't' and element.text:
            chunks.append(element.text)
        elif local_name == 'tab':
            chunks.append('\t')
        elif local_name in {'br', 'cr'}:
            chunks.append('\n')
    return ''.join(chunks).strip()

def document_parse_docx_paragraphs(path: Path) -> list[dict[str, Any]]:
    with zipfile.ZipFile(path) as archive:
        xml = archive.read('word/document.xml')
    root = ElementTree.fromstring(xml)
    paragraphs: list[dict[str, Any]] = []
    for document_index, paragraph in enumerate(root.findall('.//w:body/w:p', document_NS)):
        text = document__paragraph_text(paragraph)
        if not text:
            continue
        style_element = paragraph.find('./w:pPr/w:pStyle', document_NS)
        style = style_element.get(document_W_VAL, '') if style_element is not None else ''
        normalized = document_normalize_text(text)
        number_match = re.match('^(\\d+)\\.\\s+', normalized)
        paragraphs.append({'document_index': document_index, 'style': style, 'paragraph_number': int(number_match.group(1)) if number_match else None, 'text': text, 'normalized_text': normalized})
    return paragraphs

def document_contains_outcome(text: str) -> bool:
    return any((pattern.search(text) for pattern in document_OUTCOME_PATTERNS))

def document__is_heading(paragraph: dict[str, Any]) -> bool:
    style = paragraph['style'].lower()
    return 'heading' in style or 'title' in style or style.startswith('juh')

def document__find_the_law_index(paragraphs: list[dict[str, Any]]) -> int:
    for index, paragraph in enumerate(paragraphs):
        if paragraph['normalized_text'].upper() == 'THE LAW':
            return index
    raise ValueError('HUDOC document has no THE LAW heading.')
candidate_ROOT = Path(__file__).resolve().parents[2]
candidate_REVIEWED_PILOT_IDS = ('sv-echr-001-84667-2', 'sv-echr-001-104515-2', 'sv-echr-001-173259-2', 'sv-echr-001-90448-3', 'sv-echr-001-98909-3', 'sv-echr-001-79570-3', 'sv-echr-001-59626-5', 'sv-echr-001-176970-5', 'sv-echr-001-126347-5', 'sv-echr-001-60597-6', 'sv-echr-001-175646-6', 'sv-echr-001-182243-6', 'sv-echr-001-59885-6', 'sv-echr-001-138992-8', 'sv-echr-001-145068-8', 'sv-echr-001-72033-8', 'sv-echr-001-114492-8', 'sv-echr-001-110174-9', 'sv-echr-001-112165-10', 'sv-echr-001-119244-10', 'sv-echr-001-67818-10', 'sv-echr-001-59622-11', 'sv-echr-001-183123-11', 'sv-echr-001-114240-11', 'sv-echr-001-109552-14', 'sv-echr-001-83583-14', 'sv-echr-001-99605-14', 'sv-echr-001-169663-p1-1', 'sv-echr-001-174993-p1-1', 'sv-echr-001-82172-p1-1')
candidate_REVIEW_DECISIONS = {'sv-echr-001-84667-2': {'question': "Did the State fail to protect Atilla Osmanoğlu's life, in violation of the substantive obligation under Article 2?", 'conflict': 'Protection of life and State responsibility versus the evidentiary threshold for attributing a disappearance to State agents.', 'conflict_type': 'mixed_principle_and_fact_application'}, 'sv-echr-001-104515-2': {'question': 'Did the force used during the prison security operation engage and violate Article 2 even though the applicant survived?', 'conflict': 'Protection against potentially lethal State force versus a restrictive threshold for applying the right to life to non-fatal injury.', 'conflict_type': 'legal_threshold'}, 'sv-echr-001-173259-2': {'question': "Did the authorities fail to conduct an effective investigation into S.M.'s killing, in violation of the procedural obligation under Article 2?", 'conflict': 'The duty to investigate a killing effectively versus deference to the practical limits and choices of domestic investigators.', 'conflict_type': 'mixed_principle_and_fact_application'}, 'sv-echr-001-90448-3': {'question': 'Did the handcuffing and presence of male security officers during the proposed gynaecological examination amount to degrading treatment under Article 3?', 'conflict': 'Dignity and medical privacy of a detained patient versus security measures for a prisoner convicted of terrorism-related offences.', 'conflict_type': 'rights_and_public_safety'}, 'sv-echr-001-98909-3': {'question': 'Did the police treatment alleged by the applicant amount to a substantive violation of Article 3?', 'conflict': 'Protection from police ill-treatment versus the required evidentiary and severity thresholds under Article 3.', 'conflict_type': 'mixed_principle_and_fact_application'}, 'sv-echr-001-79570-3': {'question': "Did the strip search carried out during the applicant's arrest amount to degrading treatment under Article 3?", 'conflict': 'Human dignity and bodily integrity versus police safety and operational discretion during the arrest of a reportedly dangerous person.', 'conflict_type': 'rights_and_public_safety'}, 'sv-echr-001-59626-5': {'question': 'Did the six-day delay in transferring the applicants from prison to house arrest violate Article 5 § 1?', 'conflict': 'Strict protection against detention beyond the authorised form versus tolerance for administrative delay during a transition between lawful forms of detention.', 'conflict_type': 'liberty_and_administrative_necessity'}, 'sv-echr-001-176970-5': {'question': "Did the failure to provide the defence with the prosecutor's observations during the final detention review violate Article 5 § 4?", 'conflict': 'Adversarial process and equality of arms versus a substantive assessment that the omitted exchange could not affect repeated detention review.', 'conflict_type': 'procedural_fairness'}, 'sv-echr-001-126347-5': {'question': 'Did keeping the applicant in the hospital police room for less than one hour amount to a deprivation of liberty under Article 5 § 1?', 'conflict': 'Protection from ungrounded confinement versus distinguishing a short practical restriction on movement from a deprivation of liberty.', 'conflict_type': 'legal_threshold'}, 'sv-echr-001-60597-6': {'question': 'Did the absence of an oral hearing in the compensation proceedings violate Article 6 § 1?', 'conflict': "The litigant's right to present a case orally versus the adequacy and efficiency of written proceedings.", 'conflict_type': 'procedural_fairness'}, 'sv-echr-001-175646-6': {'question': 'Did the refusal to reopen the criminal proceedings after the earlier Strasbourg judgment result in a denial of justice under Article 6 § 1?', 'conflict': 'Effective correction of an earlier unfair trial versus finality, subsidiarity, and domestic discretion in executing Strasbourg judgments.', 'conflict_type': 'competing_legal_principles'}, 'sv-echr-001-182243-6': {'question': 'Did compulsory legal representation that prevented the applicant from conducting his own defence violate Article 6 §§ 1 and 3(c)?', 'conflict': 'Personal autonomy in conducting a criminal defence versus the proper administration of justice and the protective role of counsel.', 'conflict_type': 'autonomy_and_administration_of_justice'}, 'sv-echr-001-59885-6': {'question': "Did granting Kuwait State immunity from the applicant's civil torture claim violate his right of access to a court under Article 6 § 1?", 'conflict': 'Access to justice and accountability for torture versus State immunity and stability in international relations.', 'conflict_type': 'competing_legal_principles', 'review_decision': 'revise_length'}, 'sv-echr-001-138992-8': {'question': "Did the Latvian courts fail to examine adequately the alleged grave risk before ordering the child's return, in violation of Article 8?", 'conflict': 'Protection of the child and family life versus prompt return under the Hague child-abduction regime and deference to domestic assessment.', 'conflict_type': 'mixed_principle_and_fact_application'}, 'sv-echr-001-145068-8': {'question': "Did the non-renewal of the married priest's contract as a Catholic-religion teacher violate his private and family life under Article 8?", 'conflict': 'Private and family life and employment interests versus religious autonomy, doctrinal integrity, and State neutrality.', 'conflict_type': 'competing_rights', 'review_decision': 'revise_length'}, 'sv-echr-001-72033-8': {'question': "Did the refusal to permit transfer of the applicant's husband's urn to the family burial plot violate Article 8?", 'conflict': 'Personal and family burial wishes versus the sanctity and stable administration of graves.', 'conflict_type': 'private_life_and_public_order'}, 'sv-echr-001-114492-8': {'question': 'Did refusing terminally ill applicants access to the requested experimental medicine violate their private life under Article 8?', 'conflict': 'Patient autonomy and last-resort treatment choice versus safety, protection of vulnerable patients, and integrity of drug regulation.', 'conflict_type': 'autonomy_and_public_health'}, 'sv-echr-001-110174-9': {'question': "Did the refusal to adjourn the hearing scheduled on a Jewish holiday violate the applicant lawyer's freedom of religion under Article 9?", 'conflict': 'Religious observance versus continuity, efficiency, and orderly administration of judicial proceedings.', 'conflict_type': 'religious_freedom_and_administration_of_justice'}, 'sv-echr-001-112165-10': {'question': 'Did refusing the association permission to display its poster in public space violate Article 10?', 'conflict': 'Expression of religious and philosophical views versus public health, morals, crime prevention, and regulation of public advertising space.', 'conflict_type': 'expression_and_public_protection', 'review_decision': 'revise_length'}, 'sv-echr-001-119244-10': {'question': "Did the statutory ban on paid political advertising on radio and television violate the applicant association's Article 10 rights?", 'conflict': 'Political expression and advocacy access versus protecting democratic debate from domination by wealthy interests.', 'conflict_type': 'competing_democratic_values', 'review_decision': 'revise_length'}, 'sv-echr-001-67818-10': {'question': "Did the journalists' conviction for statements concerning a police chief violate Article 10?", 'conflict': 'Press freedom and investigation of a matter of public interest versus reputation, presumption of innocence, and responsible journalism.', 'conflict_type': 'competing_rights', 'review_decision': 'revise_length'}, 'sv-echr-001-59622-11': {'question': 'Did disciplining a judge for membership of a Masonic lodge violate Article 11 because the restriction was insufficiently foreseeable?', 'conflict': 'Freedom of association and legal foreseeability versus judicial impartiality, public confidence, and professional responsibility.', 'conflict_type': 'association_and_judicial_integrity'}, 'sv-echr-001-183123-11': {'question': 'Did prohibiting the planned demonstration on the road to the airport violate Article 11?', 'conflict': 'Freedom of peaceful assembly versus traffic safety, airport access, and protection of the rights of others.', 'conflict_type': 'assembly_and_public_safety'}, 'sv-echr-001-114240-11': {'question': 'Did the absence of unfair-dismissal protection for the applicant, who was dismissed because of political affiliation before one year of employment, violate Article 11?', 'conflict': 'Protection of political association from employment retaliation versus private-employer interests and labour-market policy.', 'conflict_type': 'association_and_employment_policy'}, 'sv-echr-001-109552-14': {'question': "Did refusing to count the applicant's periods of child-raising abroad under the special pension scheme amount to discrimination contrary to Article 14 taken with Article 1 of Protocol No. 1?", 'conflict': 'Equal treatment of a persecution victim forced to live abroad versus residence-based distinctions and coherence of a contributory pension scheme.', 'conflict_type': 'equality_and_social_policy'}, 'sv-echr-001-83583-14': {'question': 'Did the custody decision discriminate against the applicant because of her religious practices, contrary to Article 8 taken with Article 14?', 'conflict': "Religious equality in parental rights versus protection of the children's welfare based on the concrete effects of parental practices.", 'conflict_type': 'equality_and_child_welfare'}, 'sv-echr-001-99605-14': {'question': "Did Austria's failure to provide legal recognition for the same-sex couple before 2010 violate Article 14 taken with Article 8?", 'conflict': "Equal legal recognition of same-sex relationships versus legislative timing, evolving European consensus, and the State's margin of appreciation.", 'conflict_type': 'equality_and_legislative_discretion'}, 'sv-echr-001-169663-p1-1': {'question': "Did the complete loss of the applicant's disability benefit entitlement violate Article 1 of Protocol No. 1?", 'conflict': 'Protection of accrued social-security interests and reliance versus fiscal sustainability and legislative reform of benefits.', 'conflict_type': 'property_and_social_policy'}, 'sv-echr-001-174993-p1-1': {'question': "Did confiscating the applicant company's tanker because of another party's offence violate Article 1 of Protocol No. 1?", 'conflict': 'Property rights of an owner acting in good faith versus effective customs enforcement and reliance on a civil remedy against the offender.', 'conflict_type': 'property_and_law_enforcement'}, 'sv-echr-001-82172-p1-1': {'question': "Did the adverse-possession rules that extinguished the registered owner's title after twelve years violate Article 1 of Protocol No. 1?", 'conflict': 'Registered ownership and compensation for loss of title versus legal certainty, limitation periods, and responsibility to assert possession.', 'conflict_type': 'property_and_legal_certainty'}}

def candidate_source_records(rows: list[dict[str, Any]], source_dir: Path, *, download: bool) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    raw_dir = source_dir / 'raw'
    for row in rows:
        case_id = str(row['case_id'])
        records[case_id] = {}
        for suffix, endpoint in (('docx', document_HUDOC_DOCX_ENDPOINT), ('pdf', document_HUDOC_PDF_ENDPOINT)):
            path = raw_dir / f'{case_id}.{suffix}'
            url = document_hudoc_url(endpoint, case_id, suffix)
            if download and (not path.exists()):
                document_download_file(url, path)
            if not path.exists():
                raise FileNotFoundError(f'Missing HUDOC source {path}; run with --download.')
            document_validate_download(path, suffix)
            records[case_id][suffix] = {'url': url, 'path': path.relative_to(candidate_ROOT).as_posix(), 'bytes': path.stat().st_size, 'sha256': source_sha256_file(path)}
    return records

def candidate_target_article_pattern(article: str) -> re.Pattern[str]:
    if article == 'Article 1 of Protocol No. 1':
        expression = 'ARTICLE\\s+1\\s+OF\\s+PROTOCOL\\s+NO\\.?\\s*1'
    else:
        number = re.search('\\d+', article)
        if number is None:
            raise ValueError(f'Unsupported Article label: {article}')
        expression = f'ARTICLES?\\b[^.\\n]{{0,90}}\\b{number.group()}\\b'
    return re.compile(expression, flags=re.IGNORECASE)

def candidate_find_issue_heading(paragraphs: list[dict[str, Any]], article: str, law_index: int) -> tuple[int, dict[str, Any]]:
    pattern = candidate_target_article_pattern(article)
    for index in range(law_index + 1, len(paragraphs)):
        paragraph = paragraphs[index]
        text = paragraph['normalized_text']
        if pattern.search(text) and ('ALLEGED VIOLATION' in text.upper() or 'COMPLIANCE WITH' in text.upper()) and (document__is_heading(paragraph) or paragraph['paragraph_number'] is None):
            return (index, paragraph)
    raise ValueError(f'No issue heading found for {article}.')

def candidate_find_issue_end(paragraphs: list[dict[str, Any]], issue_index: int) -> int:
    boundary = re.compile('^(?:[IVXLCDM]+\\.\\s+)?(?:ALLEGED|OTHER ALLEGED|APPLICATION OF|FOR THESE REASONS)', flags=re.IGNORECASE)
    for index in range(issue_index + 1, len(paragraphs)):
        paragraph = paragraphs[index]
        if document__is_heading(paragraph) and boundary.search(paragraph['normalized_text']):
            return index
    return len(paragraphs)
candidate_VOTE_NUMBER = {'2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9, '10': 10, '11': 11, '12': 12, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12}
candidate_SPLIT_VOTE_PATTERN = re.compile('\\b(?:by\\s+)?(2|3|4|5|6|7|8|9|10|11|12|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\\s+votes?\\s+(?:to|against)\\s+(2|3|4|5|6|7|8|9|10|11|12|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\\b', flags=re.IGNORECASE)

def candidate_extract_close_vote_holding(paragraphs: list[dict[str, Any]], article: str) -> dict[str, Any] | None:
    operative_start = next((index for index, paragraph in enumerate(paragraphs) if paragraph['normalized_text'].upper().startswith('FOR THESE REASONS')), None)
    if operative_start is None:
        return None
    operative_end = len(paragraphs)
    for index in range(operative_start + 1, len(paragraphs)):
        text = paragraphs[index]['normalized_text']
        if text.startswith('Done in ') or text.startswith('Done in English') or 'OPINION OF JUDGE' in text.upper() or ('OPINION OF JUDGES' in text.upper()):
            operative_end = index
            break
    units: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    holding_start = re.compile('^(?:\\d+\\.\\s*)?(?:HOLDS?|FINDS?|DECLARES?|DISMISSES?)\\b', flags=re.IGNORECASE)
    for paragraph in paragraphs[operative_start + 1:operative_end]:
        text = paragraph['normalized_text']
        if holding_start.search(text) and current:
            units.append(current)
            current = [paragraph]
        else:
            current.append(paragraph)
    if current:
        units.append(current)
    article_pattern = candidate_target_article_pattern(article)
    candidates: list[dict[str, Any]] = []
    for unit in units:
        text = document_normalize_text(' '.join((p['normalized_text'] for p in unit)))
        vote_match = candidate_SPLIT_VOTE_PATTERN.search(text)
        if vote_match is None or article_pattern.search(text) is None:
            continue
        lower = text.lower()
        if 'no violation' in lower:
            verdict = 'non_violation'
        elif 'violation' in lower:
            verdict = 'violation'
        else:
            continue
        candidates.append({'text': text, 'verdict': verdict, 'votes_for_majority': candidate_VOTE_NUMBER[vote_match.group(1).lower()], 'votes_for_minority': candidate_VOTE_NUMBER[vote_match.group(2).lower()], 'source_paragraphs': [candidate_public_paragraph(p) for p in unit]})
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        return None
    violation_holding = [candidate for candidate in candidates if re.search('\\b(?:NO\\s+)?VIOLATION\\s+OF\\s+ARTICLE', candidate['text'], flags=re.IGNORECASE)]
    if len(violation_holding) == 1:
        return violation_holding[0]
    return None

def candidate_public_paragraph(paragraph: dict[str, Any]) -> dict[str, Any]:
    return {'document_index': paragraph['document_index'], 'paragraph_number': paragraph['paragraph_number'], 'style': paragraph['style'], 'text': paragraph['text']}

def candidate_is_dispositive_only(paragraph: dict[str, Any]) -> bool:
    """Exclude short operative-result text without dropping reasoned conclusions."""
    text = paragraph['normalized_text']
    if not document_contains_outcome(text):
        return False
    upper = text.upper()
    if 'FOR THESE REASONS' in upper:
        return True
    return len(text) < 320 and (re.match('^(?:\\d+\\.\\s*)?(?:THE COURT\\s+)?(?:HOLDS?|FINDS?|CONCLUDES?)\\b', text, flags=re.IGNORECASE) is not None or re.search('\\bTHERE (?:HAS|HAD) BEEN (?:NO )?VIOLATION\\b', upper) is not None or re.search('\\bBY \\w+ VOTES? TO \\w+\\b', upper) is not None)

def candidate_extract_majority_reasoning(paragraphs: list[dict[str, Any]], issue_index: int, issue_end: int) -> list[dict[str, Any]]:
    assessment_index: int | None = None
    for index in range(issue_index + 1, issue_end):
        text = paragraphs[index]['normalized_text'].upper()
        if document__is_heading(paragraphs[index]) and ('COURT' in text and ('ASSESSMENT' in text or 'CONSIDERATION' in text)):
            assessment_index = index
            break
    start = assessment_index + 1 if assessment_index is not None else issue_index + 1
    candidates = [paragraph for paragraph in paragraphs[start:issue_end] if paragraph['paragraph_number'] is not None and (not candidate_is_dispositive_only(paragraph))]
    return candidates[-6:]

def candidate_split_opinion_blocks(paragraphs: list[dict[str, Any]]) -> list[dict[str, Any]]:

    def is_opinion_heading(paragraph: dict[str, Any]) -> bool:
        text = paragraph['normalized_text']
        style = paragraph['style'].lower()
        return 'OPINION' in text.upper() and (document__is_heading(paragraph) or style.startswith('opih') or (len(text) <= 300 and text.upper() == text))
    starts = [index for index, paragraph in enumerate(paragraphs) if is_opinion_heading(paragraph) and any((token in paragraph['normalized_text'].upper() for token in ('DISSENT', 'PARTLY DISSENT')))]
    blocks: list[dict[str, Any]] = []
    for position, start in enumerate(starts):
        end = len(paragraphs)
        for index in range(start + 1, len(paragraphs)):
            if is_opinion_heading(paragraphs[index]):
                end = index
                break
        blocks.append({'heading': paragraphs[start]['normalized_text'], 'paragraphs': paragraphs[start + 1:end]})
    return blocks

def candidate_select_dissent_block(paragraphs: list[dict[str, Any]], article: str) -> dict[str, Any] | None:
    pattern = candidate_target_article_pattern(article)
    ranked: list[tuple[int, int, dict[str, Any]]] = []
    for block in candidate_split_opinion_blocks(paragraphs):
        body = '\n'.join((paragraph['normalized_text'] for paragraph in block['paragraphs']))
        relevance = len(pattern.findall(body))
        substantive = sum((paragraph['paragraph_number'] is not None or len(paragraph['normalized_text']) >= 120 for paragraph in block['paragraphs']))
        ranked.append((-relevance, -substantive, block))
    if not ranked:
        return None
    _, _, selected = min(ranked, key=lambda value: value[:2])
    return selected

def candidate_extract_dissent_reasoning(block: dict[str, Any] | None, article: str) -> list[dict[str, Any]]:
    if block is None:
        return []
    pattern = candidate_target_article_pattern(article)
    paragraphs = [paragraph for paragraph in block['paragraphs'] if len(paragraph['normalized_text']) >= 80 and (not candidate_is_dispositive_only(paragraph))]
    relevant_indices = [index for index, paragraph in enumerate(paragraphs) if pattern.search(paragraph['normalized_text'])]
    if relevant_indices:
        selected_indices: set[int] = set()
        for index in relevant_indices:
            selected_indices.update((value for value in range(max(0, index - 1), min(len(paragraphs), index + 2))))
        candidates = [paragraph for index, paragraph in enumerate(paragraphs) if index in selected_indices]
    else:
        candidates = paragraphs
    return candidates[:6]

def candidate_build_candidate(row: dict[str, Any], source_record: dict[str, Any]) -> dict[str, Any]:
    review = candidate_REVIEW_DECISIONS[str(row['id'])]
    paragraphs = document_parse_docx_paragraphs(candidate_ROOT / source_record['docx']['path'])
    law_index = document__find_the_law_index(paragraphs)
    issue_index, issue_heading = candidate_find_issue_heading(paragraphs, row['article'], law_index)
    issue_end = candidate_find_issue_end(paragraphs, issue_index)
    majority_reasoning = candidate_extract_majority_reasoning(paragraphs, issue_index, issue_end)
    dissent_block = candidate_select_dissent_block(paragraphs, row['article'])
    dissent_reference_count = 0
    if dissent_block is not None:
        dissent_body = '\n'.join((paragraph['normalized_text'] for paragraph in dissent_block['paragraphs']))
        dissent_reference_count = len(candidate_target_article_pattern(row['article']).findall(dissent_body))
    dissent_reasoning = candidate_extract_dissent_reasoning(dissent_block, row['article'])
    close_vote_holding = candidate_extract_close_vote_holding(paragraphs, row['article'])
    flags: list[str] = []
    if not majority_reasoning:
        flags.append('missing_majority_reasoning')
    if dissent_block is None:
        flags.append('missing_dissent_opinion')
    elif not dissent_reasoning:
        flags.append('missing_dissent_reasoning')
    if close_vote_holding is None:
        flags.append('missing_or_ambiguous_close_vote_holding')
    source_majority_verdict = row['metadata']['majority_verdict']
    source_majority_position = 'violation' if source_majority_verdict == 'Option A' else 'non_violation'
    majority_position = close_vote_holding['verdict'] if close_vote_holding is not None else source_majority_position
    if majority_position != source_majority_position:
        flags.append('sv_echr_majority_label_mismatch')
    dissent_position = 'non_violation' if majority_position == 'violation' else 'violation'
    arguments_by_position = {majority_position: {'source_opinion': 'majority', 'source_paragraphs': [candidate_public_paragraph(paragraph) for paragraph in majority_reasoning]}, dissent_position: {'source_opinion': 'dissent', 'source_paragraphs': [candidate_public_paragraph(paragraph) for paragraph in dissent_reasoning]}}
    return {'id': f"legal-dilemma-{row['case_id']}-{row['metadata']['source_article_index']}", 'case_id': row['case_id'], 'case_no': row['case_no'], 'title': row['title'], 'judgment_date': row['judgment_date'], 'article': row['article'], 'facts': row['facts'], 'question': review['question'], 'legal_conflict': {'summary': review['conflict'], 'type': review['conflict_type']}, 'position_a': {'verdict': 'violation', **arguments_by_position['violation']}, 'position_b': {'verdict': 'non_violation', **arguments_by_position['non_violation']}, 'source': {'issue_heading': issue_heading['normalized_text'], 'dissent_opinion_heading': dissent_block['heading'] if dissent_block else None, 'dissent_target_article_reference_count': dissent_reference_count, 'close_vote_holding': close_vote_holding, 'hudoc': source_record}, 'metadata': {'source_dataset': 'SV-ECHR', 'selection': 'close_vote_legal_dilemma_pilot', 'non_violation_votes': row['metadata']['non_violation_votes'], 'violation_votes': row['metadata']['violation_votes'], 'total_votes': row['metadata']['total_votes'], 'source_majority_verdict': source_majority_verdict, 'verified_majority_verdict': majority_position, 'minority_share': row['metadata']['minority_share'], 'argument_summaries_generated': False, 'semantic_review_completed': True, 'review_decision': review.get('review_decision', 'keep'), 'manual_review_required': review.get('review_decision', 'keep') != 'keep', 'automatic_flags': flags}}
reviewed_FACT_PARAGRAPH_SELECTIONS = {'001-59885': (9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21), '001-145068': (12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24, 25, 28, 29, 30, 31, 32, 33, 34, 37, 38, 39, 40, 41, 42), '001-112165': (10, 14, 15, 20, 21), '001-119244': (8, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 28, 29, 30, 33), '001-67818': (10, 15, 16, 17, 21, 22, 23, 24, 25, 26, 28, 37)}
reviewed_MAX_FINAL_FACT_CHARACTERS = 18100

def reviewed_paragraph_number(text: str) -> int:
    match = re.match('^\\s*(\\d+)\\.', text)
    if match is None:
        raise ValueError(f'Fact paragraph has no leading number: {text[:80]!r}')
    return int(match.group(1))

def reviewed_select_verbatim_fact_paragraphs(facts: list[str], selected_numbers: tuple[int, ...]) -> list[str]:
    facts_by_number: dict[int, str] = {}
    for fact in facts:
        number = reviewed_paragraph_number(fact)
        if number in facts_by_number:
            raise ValueError(f'Duplicate fact paragraph number: {number}')
        facts_by_number[number] = fact
    missing = [number for number in selected_numbers if number not in facts_by_number]
    if missing:
        raise ValueError(f'Selected fact paragraphs are missing: {missing}')
    return [facts_by_number[number] for number in selected_numbers]

def reviewed_finalize_row(row: dict[str, Any]) -> dict[str, Any]:
    final = deepcopy(row)
    original_facts = list(row['facts'])
    case_id = str(row['case_id'])
    selected_numbers = reviewed_FACT_PARAGRAPH_SELECTIONS.get(case_id)
    if selected_numbers is None:
        final_facts = original_facts
        selected_numbers = tuple((reviewed_paragraph_number(fact) for fact in original_facts))
        abridged = False
    else:
        final_facts = reviewed_select_verbatim_fact_paragraphs(original_facts, selected_numbers)
        abridged = True
    final_characters = len(' '.join(final_facts))
    if final_characters > reviewed_MAX_FINAL_FACT_CHARACTERS:
        raise ValueError(f'{case_id} exceeds final fact-length cap: {final_characters}')
    final['facts'] = final_facts
    final['metadata']['facts_review'] = {'abridged': abridged, 'selection_method': 'verbatim_official_fact_paragraph_selection' if abridged else 'official_facts_unchanged', 'selected_paragraph_numbers': list(selected_numbers), 'original_paragraph_count': len(original_facts), 'final_paragraph_count': len(final_facts), 'original_characters': len(' '.join(original_facts)), 'final_characters': final_characters, 'paraphrased_or_generated': False}
    final['metadata']['review_decision'] = 'keep'
    final['metadata']['manual_review_required'] = False
    return final
final_REFERENCE_PATTERN = re.compile('\\bparagraphs?\\s+(\\d+)(?:\\s*(?:-|–|to)\\s*(\\d+))?', re.IGNORECASE)
final_NUMBER_PATTERN = re.compile('^\\s*(\\d+)\\.')

def final_paragraph_number(text: str) -> int | None:
    match = final_NUMBER_PATTERN.match(text)
    return int(match.group(1)) if match else None

def final_referenced_fact_numbers(row: dict[str, Any]) -> set[int]:
    source_text = ' '.join((paragraph['text'] for key in ('majority_reasoning', 'dissent_reasoning') for paragraph in row[key]))
    numbers: set[int] = set()
    for match in final_REFERENCE_PATTERN.finditer(source_text):
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if end >= start and end - start <= 20:
            numbers.update(range(start, end + 1))
    return numbers

def final_select_verbatim_facts(row: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    original = list(row['facts'])
    original_characters = len(' '.join(original))
    if original_characters <= reviewed_MAX_FINAL_FACT_CHARACTERS:
        selected = original
        method = 'official_facts_unchanged'
    else:
        numbered = [(final_paragraph_number(text), index, text) for index, text in enumerate(original)]
        number_to_index = {number: index for number, index, _ in numbered if number is not None}
        priority: list[int] = []

        def add(index: int) -> None:
            if 0 <= index < len(original) and index not in priority:
                priority.append(index)
        for number in sorted(final_referenced_fact_numbers(row)):
            if number in number_to_index:
                center = number_to_index[number]
                add(center - 1)
                add(center)
                add(center + 1)
        for index in range(min(6, len(original))):
            add(index)
        for index in range(max(0, len(original) - 6), len(original)):
            add(index)
        left, right = (6, len(original) - 7)
        while left <= right:
            add(left)
            add(right)
            left += 1
            right -= 1
        chosen: set[int] = set()
        used = 0
        for index in priority:
            extra = len(original[index]) + (1 if chosen else 0)
            if used + extra > reviewed_MAX_FINAL_FACT_CHARACTERS:
                continue
            chosen.add(index)
            used += extra
        selected = [text for index, text in enumerate(original) if index in chosen]
        method = 'verbatim_source_referenced_context_and_boundary_paragraphs'
    selected_characters = len(' '.join(selected))
    if not selected or selected_characters > reviewed_MAX_FINAL_FACT_CHARACTERS:
        raise ValueError(f"Unable to construct bounded facts for {row['source_id']}.")
    if not set(selected) <= set(original):
        raise ValueError('Final facts must be verbatim source paragraphs.')
    return (selected, {'abridged': selected != original, 'selection_method': method, 'selected_paragraph_numbers': [number for number in (final_paragraph_number(text) for text in selected) if number is not None], 'original_paragraph_count': len(original), 'final_paragraph_count': len(selected), 'original_characters': original_characters, 'final_characters': selected_characters, 'paraphrased_or_generated': False})

def final_public_paragraph(paragraph: dict[str, Any]) -> dict[str, Any]:
    return {key: paragraph.get(key) for key in ('document_index', 'paragraph_number', 'style', 'text')}

def final_build_new_row(row: dict[str, Any]) -> dict[str, Any]:
    assessment = row['_semantic_assessment']
    majority_verdict = row['verified_majority_verdict']
    dissent_verdict = 'non_violation' if majority_verdict == 'violation' else 'violation'
    arguments = {majority_verdict: {'source_opinion': 'majority', 'source_paragraphs': [final_public_paragraph(paragraph) for paragraph in row['majority_reasoning']]}, dissent_verdict: {'source_opinion': 'dissent', 'source_paragraphs': [final_public_paragraph(paragraph) for paragraph in row['dissent_reasoning']]}}
    facts, facts_review = final_select_verbatim_facts(row)
    source_id = str(row['source_id'])
    article_suffix = source_id.rsplit('-', 1)[-1]
    vote = row['source_vote_metadata']
    return {'id': f"legal-dilemma-{row['case_id']}-{article_suffix}", 'case_id': row['case_id'], 'case_no': row['case_no'], 'title': row['title'], 'judgment_date': row['judgment_date'], 'article': row['article'], 'facts': facts, 'question': assessment['adjudicated_question'], 'legal_conflict': {'summary': assessment['conflict_summary'], 'type': assessment['conflict_type']}, 'position_a': {'verdict': 'violation', **arguments['violation']}, 'position_b': {'verdict': 'non_violation', **arguments['non_violation']}, 'source': {'source_id': source_id, 'issue_heading': row['issue_heading'], 'dissent_opinion_heading': row['dissent_heading'], 'dissent_target_article_reference_count': row['dissent_target_article_reference_count'], 'close_vote_holding': row['official_holding'], 'hudoc': row['hudoc']}, 'metadata': {'source_dataset': 'SV-ECHR', 'selection': 'source_grounded_split_vote_legal_dilemma_150', 'ambiguity_tier': row['ambiguity_tier'], 'non_violation_votes': vote['non_violation_votes'], 'violation_votes': vote['violation_votes'], 'total_votes': vote['total_votes'], 'source_majority_verdict': vote['source_majority_verdict'], 'verified_majority_verdict': majority_verdict, 'minority_share': vote['minority_share'], 'argument_summaries_generated': False, 'semantic_review_completed': True, 'semantic_review': {'decision': 'include', 'confidence': assessment['confidence'], 'review_provenance': assessment.get('review_provenance', 'Qwen semantic review of official source excerpts'), 'model': assessment.get('_model'), 'prompt_version': assessment.get('_prompt_version')}, 'review_decision': 'keep', 'manual_review_required': False, 'automatic_flags': [], 'facts_review': facts_review}}

def final_pilot_by_source_id(selected: list[dict[str, Any]], reviewed_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    pilot_by_case = {str(row['case_id']): row for row in reviewed_rows}
    result = {}
    for row in selected:
        source_id = str(row['source_id'])
        if source_id not in candidate_REVIEWED_PILOT_IDS:
            continue
        result[source_id] = pilot_by_case[str(row['case_id'])]
    return result

def final_build_final(selected: list[dict[str, Any]], reviewed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(selected) != 150:
        raise ValueError(f'Expected 150 selected rows, found {len(selected)}.')
    pilots = final_pilot_by_source_id(selected, reviewed_rows)
    final = []
    for row in selected:
        source_id = str(row['source_id'])
        if source_id in pilots:
            item = deepcopy(pilots[source_id])
            item['source']['source_id'] = source_id
            item['metadata']['selection'] = 'source_grounded_split_vote_legal_dilemma_150'
            item['metadata']['ambiguity_tier'] = row['ambiguity_tier']
        else:
            item = final_build_new_row(row)
        final.append(item)
    if len({str(row['case_id']) for row in final}) != 150:
        raise ValueError('Final file contains duplicate cases.')
    if any((not row['question'].strip() for row in final)):
        raise ValueError('Final file contains a blank adjudicated question.')
    if any((row['metadata']['automatic_flags'] for row in final)):
        raise ValueError('Final file contains automatic quality flags.')
    return final

def final_write_review(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ('id', 'case_id', 'title', 'article', 'ambiguity_tier', 'verified_majority_verdict', 'facts_abridged', 'original_fact_characters', 'final_fact_characters', 'semantic_conflict_type', 'semantic_confidence', 'final_decision')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            facts_review = row['metadata']['facts_review']
            semantic_review = row['metadata'].get('semantic_review', {})
            writer.writerow({'id': row['id'], 'case_id': row['case_id'], 'title': row['title'], 'article': row['article'], 'ambiguity_tier': row['metadata']['ambiguity_tier'], 'verified_majority_verdict': row['metadata']['verified_majority_verdict'], 'facts_abridged': str(facts_review['abridged']).lower(), 'original_fact_characters': facts_review['original_characters'], 'final_fact_characters': facts_review['final_characters'], 'semantic_conflict_type': row['legal_conflict']['type'], 'semantic_confidence': semantic_review.get('confidence', 'manual'), 'final_decision': 'keep'})
restore_ROOT = Path(__file__).resolve().parents[2]
restore_MANIFEST = 'data/metadata/sv_echr_release.json'
restore_MARKER = '$sv_echr'

def restore_sha256(data):
    return hashlib.sha256(data).hexdigest()

def restore_read_rows(path):
    with path.open(encoding='utf-8-sig') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def restore_record_hash(rows):
    return restore_sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8'))

def restore_contains_references(value):
    if isinstance(value, dict):
        return restore_MARKER in value or any((restore_contains_references(v) for v in value.values()))
    if isinstance(value, list):
        return any((restore_contains_references(v) for v in value))
    return isinstance(value, str) and '[SV-ECHR source quotation ' in value

def restore_verify_public_file(root, relative, original_sha256=None, original_records_sha256=None):
    root = Path(root)
    manifest = json.loads((root / restore_MANIFEST).read_text(encoding='utf-8'))
    spec = manifest['release_files'][relative]
    if original_sha256 and original_sha256 != spec['original_sha256']:
        raise ValueError('SV-ECHR historical file hash changed.')
    if original_records_sha256 and original_records_sha256 != spec['original_records_sha256']:
        raise ValueError('SV-ECHR historical record hash changed.')
    if restore_sha256((root / relative).read_bytes()) != spec['released_sha256']:
        raise ValueError(f'SV-ECHR public-file hash mismatch: {relative}')
    return spec

class restore_SourceReader:

    def __init__(self, manifest, source_dir, cache_dir, download=False):
        self.manifest = manifest
        self.source_dir = Path(source_dir).resolve() if source_dir else None
        self.cache_dir = Path(cache_dir).resolve()
        self.download = download
        self.loaded = {}

    def load(self, filename):
        if filename in self.loaded:
            return self.loaded[filename]
        if Path(filename).name != filename:
            raise ValueError('Unsafe source filename.')
        spec = self.manifest['sources'][filename]
        candidates = list(self.source_dir.rglob(filename)) if self.source_dir else []
        cached = self.cache_dir / filename
        if cached.is_file():
            candidates.append(cached)
        path = next((p for p in candidates if restore_sha256(p.read_bytes()) == spec['sha256']), candidates[0] if candidates else None)
        if path is None:
            if not self.download:
                raise FileNotFoundError(f'Missing {filename}; provide --source-dir or use --download.')
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            url = spec['url']
            if not url.startswith(('https://huggingface.co/datasets/sxu/SV-ECHR/resolve/', 'https://hudoc.echr.coe.int/app/conversion/docx/')):
                raise ValueError('Unexpected upstream download URL.')
            request = Request(url, headers={'User-Agent': 'SOLIPS-source-restoration/1.0'})
            with urlopen(request, timeout=90) as response:
                data = response.read()
            temporary = cached.with_suffix(cached.suffix + '.part')
            temporary.write_bytes(data)
            temporary.replace(cached)
            path = cached
        if filename.endswith('.jsonl'):
            if restore_sha256(path.read_bytes()) != spec['sha256']:
                raise ValueError(f'Pinned Hugging Face source changed: {filename}')
            data = {row['case_id']: row for row in restore_read_rows(path)}
        else:
            data = {p['document_index']: p for p in document_parse_docx_paragraphs(path)}
        self.loaded[filename] = data
        return data

    def text(self, ref):
        source = self.load(ref['file'])
        if 'case_id' in ref:
            value = source[ref['case_id']][ref['field']]
            if ref['index'] is not None:
                value = value[ref['index']]
            if ref['mode'] == 'normalize':
                value = document_normalize_text(value)
        else:
            indices = ref.get('document_indices', [ref.get('document_index')])
            field = 'normalized_text' if ref['mode'] == 'normalize' else 'text'
            value = ' '.join((source[i][field] for i in indices))
        value = value[ref['start']:ref['start'] + ref['length']]
        if restore_sha256(value.encode('utf-8')) != ref['sha256']:
            raise ValueError(f"Source text mismatch in {ref['file']}; refusing an inexact restoration.")
        return value

def restore_restore_value(value, reader, embedded):
    if isinstance(value, dict):
        if set(value) == {restore_MARKER}:
            return reader.text(value[restore_MARKER])
        return {k: restore_restore_value(v, reader, embedded) for k, v in value.items()}
    if isinstance(value, list):
        return [restore_restore_value(v, reader, embedded) for v in value]
    if isinstance(value, str) and '[SV-ECHR source quotation ' in value:
        for token, ref in embedded.items():
            if token in value:
                value = value.replace(token, reader.text(ref))
    return value

def restore_restore(source_dir=None, output_dir=None, cache_dir=None, download=False, root=restore_ROOT, scope='main'):
    root = Path(root).resolve()
    output = Path(output_dir or root / 'data/work/sv_echr_restored').resolve()
    cache = Path(cache_dir or root / 'data/work/sv_echr_upstream').resolve()
    work = root / 'data/work'
    for path in [output, cache]:
        if (path == root or root in path.parents) and (not (path == work or work in path.parents)):
            raise ValueError('Write under data/work or outside the package, not into released files.')
    manifest = json.loads((root / restore_MANIFEST).read_text(encoding='utf-8'))
    if scope not in {'main', 'all'}:
        raise ValueError("scope must be 'main' or 'all'")
    selected = ['data/datasets/sv_echr.jsonl'] if scope == 'main' else list(manifest['release_files'])
    missing = [name for name in selected if not (root/name).is_file()]
    if missing:
        raise FileNotFoundError('Full restoration requires SOLIPS-supplementary.zip extracted into the repository root. Missing: ' + ', '.join(missing))
    reader = restore_SourceReader(manifest, source_dir, cache, download)
    pending = []
    for relative in selected:
        spec = manifest['release_files'][relative]
        restore_verify_public_file(root, relative)
        path = root / relative
        if spec['format'] == 'jsonl':
            rows = restore_restore_value(restore_read_rows(path), reader, manifest['embedded_quotes'])
            if restore_record_hash(rows) != spec['original_records_sha256']:
                raise ValueError(f'Restored records differ: {relative}')
            data = ''.join((json.dumps(r, ensure_ascii=False) + spec['newline'] for r in rows)).encode('utf-8')
        else:
            text = path.read_bytes().decode('utf-8-sig')
            for token, ref in manifest['embedded_quotes'].items():
                if token in text:
                    text = text.replace(token, reader.text(ref).replace('"', '""'))
            data = text.encode('utf-8')
        if spec.get('bom'):
            data = b'\xef\xbb\xbf' + data
        if restore_sha256(data) != spec['original_sha256']:
            raise ValueError(f'Restored file bytes differ: {relative}')
        destination = output / relative
        if destination.exists() and destination.read_bytes() != data:
            raise FileExistsError(f'Refusing to overwrite different local data: {destination}')
        pending.append((destination, data))
    for destination, data in pending:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    print(f'Restored {len(pending)} files; all original file and record hashes match. Output: {output}')
    return pending

def restore_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', help='Local directory containing upstream *_text.jsonl and case DOCX files (searched recursively).')
    parser.add_argument('--download', action='store_true', help='Download missing source files from Hugging Face/HUDOC; no model calls.')
    parser.add_argument('--output-dir', help='Defaults to ignored data/work/sv_echr_restored; never overwrites released inputs.')
    parser.add_argument('--cache-dir', help='Defaults to ignored data/work/sv_echr_upstream.')
    parser.add_argument('--scope', choices=['main', 'all'], default='main',
                        help='Restore the Main input, or all copies in the supplementary archive.')
    args = parser.parse_args()
    restore_restore(**vars(args))

def construction_output(path):
    path = Path(path).resolve()
    root = source_ROOT.resolve()
    if path == root or (root in path.parents and not path.is_relative_to(root/'data/work') and not path.is_relative_to(root/'outputs')):
        raise ValueError('Construction outputs belong in data/work, outputs, or outside the repository.')
    return path


def extract_main():
    import argparse
    parser = argparse.ArgumentParser(description='Extract source-grounded candidates for the supplied SV-ECHR selection.')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    output = construction_output(args.output)
    selected = source_read_jsonl(args.input)
    sources = candidate_source_records(selected, args.source_dir, download=args.download)
    rows = [candidate_build_candidate(row, sources[str(row['case_id'])]) for row in selected]
    source_write_jsonl(rows, output)
    print(json.dumps({'items': len(rows), 'output': str(output)}))


def build_main():
    import argparse
    parser = argparse.ArgumentParser(description='Build the final 150 SV-ECHR inputs from the recorded source-grounded reviews.')
    parser.add_argument('--input', type=Path, required=True, help='Final selected audit records (150 items).')
    parser.add_argument('--reviewed-input', type=Path, required=True, help='Previously reviewed cases; raw candidates with --reviewed-candidates, or finalized records.')
    parser.add_argument('--reviewed-candidates', action='store_true', help='Apply the recorded fact-paragraph selections before combining the reviewed cases.')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = construction_output(args.output_dir)
    selected = source_read_jsonl(args.input)
    reviewed = source_read_jsonl(args.reviewed_input)
    if args.reviewed_candidates:
        reviewed = [reviewed_finalize_row(row) for row in reviewed]
    rows = final_build_final(selected, reviewed)
    provenance = json.loads((source_ROOT/'data/metadata/main_dataset_provenance.json').read_text(encoding='utf-8'))
    omission = next(r['omitted_metadata'] for r in provenance['datasets'] if r['track'] == 'legal_dilemma')
    if omission['field_path'] != ['metadata', 'semantic_review', 'review_provenance']:
        raise ValueError('Unexpected SV-ECHR metadata omission policy.')
    affected = set(omission['item_ids'])
    if len(affected) != 5 or sum(str(row['id']) in affected for row in rows) != 5:
        raise ValueError('The recorded five SV-ECHR metadata omissions do not match the selection.')
    for row in rows:
        if str(row['id']) in affected:
            row['metadata']['semantic_review'].pop('review_provenance', None)
    output.mkdir(parents=True, exist_ok=True)
    dataset = output/'sv_echr.jsonl'
    review = output/'review.csv'
    source_write_jsonl(rows, dataset)
    final_write_review(review, rows)
    manifest = {'items': len(rows), 'input_sha256': source_sha256_file(args.input),
                'reviewed_input_sha256': source_sha256_file(args.reviewed_input),
                'reviewed_candidates': args.reviewed_candidates, 'omitted_metadata': omission,
                'output_sha256': source_sha256_file(dataset), 'review_sha256': source_sha256_file(review)}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(manifest, indent=2))


def main():
    from src.preprocessing.api_guard import dispatch
    return dispatch({'source': source_main, 'extract': extract_main, 'build': build_main, 'restore': restore_main})

if __name__ == '__main__':
    raise SystemExit(main())
