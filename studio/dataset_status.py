"""Dataset readiness shared by the Create tab and training orchestration."""
from .domain import intent_digest
from .caption_processing import caption_text_current, reviewed_caption_current
from . import object_preparation as objects


def needs_caption_preparation(project, image):
    if not image.get('included', True) or image.get('manual') or reviewed_caption_current(project, image):
        return False
    return bool(not image.get('caption', '').strip() or
                image.get('intent_digest') != intent_digest(project) or image.get('preparation_stale') or
                project['kind'] == 'object' and image.get('caption_source') == 'connected' and image.get('object_caption_version') != 1 or
                project['kind'] in {'style', 'concept'} and image.get('caption_source') == 'connected' and not caption_text_current(project, image) or
                image.get('caption_source') in {'joycaption', 'custom'} and not caption_text_current(project, image))


def dataset_status(project, images):
    included = [i for i in images if i.get('included', True)]
    pending, attention = 0, 0
    for image in included:
        caption = image.get('caption', '').strip()
        if image.get('preparation_error'):
            attention += 1
        elif (project['kind'] == 'object' and objects.selection(project, image)['status'] != 'ready'
              or needs_caption_preparation(project, image)):
            pending += 1
        elif (not caption or image.get('intent_digest') != intent_digest(project) or image.get('preparation_stale')
              or project.get('trigger') and project['trigger'].casefold() not in caption.casefold()
              or project.get('training_mode') != 'automatic' and
              (image.get('warnings') and not image.get('reviewed') or image.get('visual_review', {}).get('status') == 'concerns')):
            attention += 1
    return {'state': 'empty' if not included else 'attention' if attention else 'pending' if pending else 'ready',
            'included': len(included), 'pending': pending, 'attention': attention,
            'ready': len(included) - pending - attention}
