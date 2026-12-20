"""Keep the owner progress label separate from speculative worker telemetry."""


def owner_status(event):
    context = event.get('context') or {}
    stage = event.get('stage', '')
    if context.get('evaluation') == 'parallel_preparation' or stage == 'parallel_worker':
        return None
    location = [str(context['chunk'])] if context.get('chunk') else []
    for name in ('layer', 'contour'):
        if context.get(name) is not None:
            location.append(f"{name} {context[name]}")
    return event.get('message') or stage, ' · '.join(location) or stage.replace('_', ' ')
