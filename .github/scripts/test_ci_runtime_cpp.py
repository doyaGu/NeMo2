from pathlib import Path
import unittest

from check_runtime_cpp import check, runtime_file


class RuntimeCppTests(unittest.TestCase):
    def test_scope(self):
        for path in ('Source/VxMath/include/XText.h', 'Source/BuildingBlocks/Physics/CKPhysicsManager.cpp',
                     'android/native/Host.cpp'):
            self.assertTrue(runtime_file(Path(path)))
        for path in ('Source/CK2/tests/Test.cpp', 'Source/VxMath/tools/include/XTextStream.h',
                     'Source/BuildingBlocks/Physics/ivp/upstream/a.hxx', 'Source/VxMath/deps/stb/a.h',
                     'Source/BuildingBlocks/3DTrans/qhull/src/a.cpp'):
            self.assertFalse(runtime_file(Path(path)))

    def test_violations(self):
        for source in ('namespace /* private */\n{', '# include <vector>', 'std :: string s;',
                       'std::lower_bound(a,b,x);', 'std::ofstream log;', 'using namespace std;'):
            self.assertTrue(list(check(source)), source)

    def test_allowed(self):
        source = '''// namespace {
        static const char *text = "std::vector";
        namespace CKRender { /* #include <algorithm> */ }
        const char *shader = R"src(std::string)src";
        std::atomic<int> pending;
        static void Copy(void *p, const void *q) { std::memcpy(p, q, 4); }
        '''
        self.assertEqual(list(check(source)), [])
