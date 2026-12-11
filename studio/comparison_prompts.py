"""Compose comparison shots from details in the run's frozen training captions."""
from collections import Counter
import re


SHOTS = (
    ('Face close-up', ('expression', 'hair_style', 'lighting', 'background', 'accessories', 'medium')),
    ('Medium waist-up portrait', ('clothing', 'background', 'lighting', 'accessories', 'hair_style', 'medium')),
    ('Full-body picture', ('pose', 'clothing', 'background', 'lighting', 'medium')),
)
FRAMING = re.compile(r'\b(?:close[- ]?up|headshot|portrait|waist[- ]up|full[- ](?:body|length)|'
                     r'head[- ]and[- ]shoulders|wide shot|cropped|out of frame)\b', re.I)
# Manual and older captions can lack typed facts. Extract short scene phrases
# from the final caption so superseded automatic observations stay out.
CAPTION_DETAIL = re.compile(
    r'\b(?P<clothing>(?:wearing|wears|dressed in)\s+)|'
    r'\b(?P<background>(?:beside|against|in front of|near|inside|outdoors|indoors)\b|in (?:a|an|the)\s+)|'
    r'\b(?P<lighting>(?:(?:soft|warm|cool|natural|diffuse[d]?|bright|window|studio|evening|side)\s+)*'
    r'(?:daylight|sunlight|light(?:ing)?))\b|'
    r'\b(?P<expression>smiling|laughing|looking (?:at|toward|away))\b|'
    r'\b(?P<pose>standing|sitting|seated|walking|kneeling)\b', re.I)
TAG_DETAIL = re.compile(
    r'\b(?P<background>wall|backdrop|background|garden|forest|room|studio|beach|street|park)\b|'
    r'\b(?P<clothing>shirt|sweater|jacket|blouse|coat|dress|outfit|suit|scarf|uniform)\b|'
    r'\b(?P<hair_style>hair|braid|ponytail|curls)\b|'
    r'\b(?P<accessories>earrings|glasses|necklace|hat)\b', re.I)


def caption_details(image):
    caption = image.get('caption', '')
    facts = [(f['attribute'], f['text']) for f in image.get('caption_facts', [])
             if f.get('attribute') and f.get('text') and f['text'].casefold() in caption.casefold()]
    if facts and not image.get('manual'):
        return facts
    details = []
    for clause in re.split(r'[,;.!?\n]', caption):
        if re.search(r'\b(?:no|not|never|without|possibly|perhaps|unclear|uncertain)\b', clause, re.I):
            continue
        matches = list(CAPTION_DETAIL.finditer(clause))
        if not matches and len(clause.split()) <= 7:
            tag = TAG_DETAIL.search(clause)
            if tag:
                details.append((tag.lastgroup, clause.strip()))
        for i, match in enumerate(matches):
            end = matches[i+1].start() if i+1 < len(matches) else len(clause)
            phrase = re.sub(r'\s+(?:and|with|in|under|by)$', '', clause[match.start():end].strip(), flags=re.I)
            if not phrase.rstrip().endswith((' a', ' an', ' the')):
                details.append((match.lastgroup, phrase))
    return details


def comparison_prompts(project, images):
    trigger = project.get('trigger', '').strip()
    kind = project.get('kind', 'character')
    subject = {'object': f'a person with {trigger}', 'style': f'a person in the style of {trigger}',
               'concept': f'a person depicting {trigger}'}.get(kind, trigger) if trigger else 'a person'
    # Count distinct source images for each detail. Prefer recurring details
    # and take at most one detail per source and attribute in each shot.
    pool = {}
    for i, image in enumerate(images):
        if not image.get('included', True):
            continue
        for attribute, phrase in caption_details(image):
            phrase = ' '.join(phrase.split()).strip(' .,;')
            if not phrase or len(phrase) > 100 or FRAMING.search(phrase):
                continue
            if attribute == 'pose' and re.match(r'(?:smil|laugh|looking\b|gazing\b)', phrase, re.I):
                attribute = 'expression'
            pool.setdefault((attribute, phrase), set()).add(i)
    uses = Counter()
    prompts = []
    for framing, attributes in SHOTS:
        parts = [f'{framing} of {subject}' + (', visible from head to toe' if framing == 'Full-body picture' else '')]
        sources = set()
        for attribute in attributes:
            choices = [key for key, ids in pool.items() if key[0] == attribute and ids - sources]
            if not choices:
                continue
            key = min(choices, key=lambda k: (uses[k], -len(pool[k]), k[1]))
            sources.add(min(pool[key] - sources))
            uses[key] += 1
            parts.append(key[1])
            if len(parts) == 4:
                break
        prompts.append(', '.join(parts) + '.')
    return prompts
