"""Check tracked runtime sources and SDK headers in NeMo2 and its submodules."""

from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
EXCLUDED = {'deps', 'third_party', 'tests', 'test', 'tools', 'examples', 'perf', 'docs', 'diagnostics'}
VENDORED = ('Source/BuildingBlocks/3DTrans/qhull/', 'Source/BuildingBlocks/Physics/ivp/upstream/')
HEADERS = ('algorithm|execution|numeric|ranges|array|vector|deque|list|forward_list|map|set|'
           'unordered_map|unordered_set|queue|stack|span|bitset|string|string_view|regex|'
           'filesystem|iostream|istream|ostream|sstream|fstream|ios|iosfwd|streambuf|iomanip')
NAMES = ('(?:u8|u16|u32|w|basic_)?string(?:_view)?|(?:w|basic_)?(?:[io]?fstream|[io]?stringstream|'
         'iostream|istream|ostream|streambuf)|w?c(?:out|in|log|err)|endl|filesystem|'
         'vector|array|list|forward_list|deque|(?:unordered_)?(?:multi)?(?:map|set)|'
         'stack|queue|priority_queue|bitset|span|ranges|sort|stable_sort|partial_sort|'
         'min|max|minmax|clamp|lower_bound|upper_bound|equal_range|binary_search|'
         'find(?:_if(?:_not)?)?|copy(?:_if|_n|_backward)?|fill(?:_n)?|swap|reverse|'
         'transform|accumulate|for_each|remove_if|unique|any_of|all_of|none_of')
RULES = (
    (re.compile(r'\bnamespace\s*\{'), 'use file-local static helpers or a named namespace'),
    (re.compile(r'^\s*#\s*include\s*<(?:' + HEADERS + r')>', re.M), 'runtime STL header'),
    (re.compile(r'\bstd\s*::\s*(?:' + NAMES + r')\b'), 'runtime STL usage'),
    (re.compile(r'\busing\s+namespace\s+std\s*;'), 'using namespace std'),
)
LITERALS = re.compile(r'//[^\n]*|/\*.*?\*/|R"(\w*)\(.*?\)\1"|"(?:\\.|[^"\\])*"|'
                      r"'(?:\\.|[^'\\])*'", re.S)


def runtime_file(path):
    return (path.suffix.lower() in {'.cpp', '.cc', '.cxx', '.mm', '.h', '.hh', '.hpp', '.hxx', '.inl', '.ipp'}
            and not EXCLUDED.intersection(path.parts)
            and not path.as_posix().startswith(VENDORED)
            and not path.name.startswith('stb_') and path.name != 'dr_wav.h')


def check(source):
    # Ignore comments and literals while retaining line numbers.
    code = LITERALS.sub(lambda m: ' ' + '\n' * m.group().count('\n'), source)
    for pattern, message in RULES:
        for match in pattern.finditer(code):
            yield code.count('\n', 0, match.end()) + 1, message


def main():
    paths = subprocess.check_output(
        ['git', 'ls-files', '-z', '--recurse-submodules', '--', 'Source', 'android/native'], cwd=ROOT)
    checked = errors = 0
    for name in paths.decode('utf-8').split('\0'):
        path = Path(name)
        if not runtime_file(path) or not (ROOT / path).is_file():
            continue
        checked += 1
        for line, message in check((ROOT / path).read_text(encoding='utf-8-sig', errors='replace')):
            print(f'{path.as_posix()}:{line}: {message}')
            errors += 1
    print(f'Checked {checked} runtime files, found {errors} violations')
    return int(errors != 0 or not checked)


if __name__ == '__main__':
    sys.exit(main())
