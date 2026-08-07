"""Alias generators for converting between different capitalization conventions."""

import re
from functools import lru_cache as _lru_cache

__all__ = ('to_pascal', 'to_camel', 'to_snake')

# TODO: in V3, change the argument names to be more descriptive
# Generally, don't only convert from snake_case, or name the functions
# more specifically like snake_to_camel.

_UNDERSCORE_BETWEEN_ALNUM_RE = re.compile('([0-9A-Za-z])_(?=[0-9A-Z])')
_CAMEL_CASE_RE = re.compile('^[a-z]+[A-Za-z0-9]*$')
_DIGIT_LOWERCASE_RE = re.compile(r'\d[a-z]')
_LEADING_UPPERCASE_RE = re.compile('(^_*[A-Z])')

# The conversions below are pure functions of their (string) argument, and alias generators end up
# being called with the same field names over and over again (e.g. for every model of a hierarchy),
# hence the (bounded) caches, only used for actual `str` instances:
_CACHE_SIZE = 4096


def to_pascal(snake: str) -> str:
    """Convert a snake_case string to PascalCase.

    Args:
        snake: The string to convert.

    Returns:
        The PascalCase string.
    """
    if type(snake) is str:
        return _to_pascal(snake)
    return _to_pascal.__wrapped__(snake)


@_lru_cache(maxsize=_CACHE_SIZE)
def _to_pascal(snake: str) -> str:
    camel = snake.title()
    return _UNDERSCORE_BETWEEN_ALNUM_RE.sub(lambda m: m.group(1), camel)


def to_camel(snake: str) -> str:
    """Convert a snake_case string to camelCase.

    Args:
        snake: The string to convert.

    Returns:
        The converted camelCase string.
    """
    # If the string is already in camelCase and does not contain a digit followed
    # by a lowercase letter, return it as it is
    if type(snake) is str:
        if _is_camel(snake):
            return snake
        # (`to_pascal()` deliberately called through the module attribute, then the last step is cached on its own)
        return _uncapitalize(to_pascal(snake))
    if _is_camel.__wrapped__(snake):
        return snake
    return _uncapitalize.__wrapped__(to_pascal(snake))


@_lru_cache(maxsize=_CACHE_SIZE)
def _is_camel(snake: str) -> bool:
    return bool(_CAMEL_CASE_RE.match(snake) and not _DIGIT_LOWERCASE_RE.search(snake))


@_lru_cache(maxsize=_CACHE_SIZE)
def _uncapitalize(camel: str) -> str:
    return _LEADING_UPPERCASE_RE.sub(lambda m: m.group(1).lower(), camel)


def to_snake(camel: str) -> str:
    """Convert a PascalCase, camelCase, or kebab-case string to snake_case.

    Args:
        camel: The string to convert.

    Returns:
        The converted string in snake_case.
    """
    if type(camel) is str:
        return _to_snake(camel)
    return _to_snake.__wrapped__(camel)


@_lru_cache(maxsize=_CACHE_SIZE)
def _to_snake(camel: str) -> str:
    # Handle the sequence of uppercase letters followed by a lowercase letter
    snake = re.sub(r'([A-Z]+)([A-Z][a-z])', lambda m: f'{m.group(1)}_{m.group(2)}', camel)
    # Insert an underscore between a lowercase letter and an uppercase letter
    snake = re.sub(r'([a-z])([A-Z])', lambda m: f'{m.group(1)}_{m.group(2)}', snake)
    # Insert an underscore between a digit and an uppercase letter
    snake = re.sub(r'([0-9])([A-Z])', lambda m: f'{m.group(1)}_{m.group(2)}', snake)
    # Insert an underscore between a lowercase letter and a digit
    snake = re.sub(r'([a-z])([0-9])', lambda m: f'{m.group(1)}_{m.group(2)}', snake)
    # Replace hyphens with underscores to handle kebab-case
    snake = snake.replace('-', '_')
    return snake.lower()
