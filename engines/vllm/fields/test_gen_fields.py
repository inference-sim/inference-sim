# Original to blis-vllm.
"""Tests for gen_fields.py over a small synthetic vLLM tree. Run: python3 -I test_gen_fields.py"""

import ast
import io
import json
import os
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_fields  # noqa: E402

FILES = {
    "vllm/envs.py": """
        import os
        environment_variables = {
            "VLLM_B": lambda: os.getenv("VLLM_B"),
            "VLLM_A": lambda: os.getenv("VLLM_A"),
        }
    """,
    "vllm/config/sched.py": """
        from vllm.config.utils import config
        @config
        class SpeculativeConfig:
            method: str = "eagle"
            num_speculative_tokens: int = 1
            target_model_config: SkipValidation[ModelConfig] = None
        @config
        class KVConfig:
            kv_connector: str | None = None
            internal: int = field(default=0, init=False)
    """,
    "vllm/engine/arg_utils.py": """
        class EngineArgs:
            max_num_seqs: int = 128
            block_size: int | None = None
            speculative_config: dict[str, Any] | None = None
            kv_transfer_config: KVConfig | None = None
            _hidden: int = 0
            def add_cli_args(parser):
                parser.add_argument("--max-num-seqs")
                parser.add_argument("--block-size")
                parser.add_argument("--speculative-config")
                parser.add_argument("--kv-transfer-config")
        class AsyncEngineArgs(EngineArgs):
            enable_log_requests: bool = False
            def add_cli_args(parser):
                parser.add_argument("--enable-log-requests")
    """,
    "vllm/entrypoints/launchers/cli_args.py": """
        class BaseFrontendArgs:
            chat_template: str | None = None
        class FrontendArgs(BaseFrontendArgs):
            port: int = 8000
        def make_arg_parser(parser):
            parser.add_argument("model_tag", nargs="?")
            parser.add_argument("--headless")
            return parser
    """,
    "vllm/distributed/comm.py": """
        import os
        os.environ["NCCL_MAX_CTAS"] = "1"
        x = os.environ.get("SOME_OTHER")
    """,
}

# One file per read pattern of the READ RULE, each naming the variable it reads.
READS = {
    "vllm/a/get.py": 'import os\nx = os.environ.get("R_ENVIRON_GET", "0")\n',
    "vllm/a/getenv.py": 'import os\nx = os.getenv("R_OS_GETENV")\n',
    "vllm/a/imported.py": 'from os import environ, getenv\nx = environ.get("R_IMPORTED_GET")\ny = getenv("R_IMPORTED_GETENV")\n',
    "vllm/a/subscript.py": 'import os\nx = os.environ["R_SUBSCRIPT"]\n',
    "vllm/a/contains.py": 'import os\nif "R_IN" in os.environ or "R_NOT_IN" not in os.environ:\n    pass\n',
    "vllm/a/setdefault.py": 'import os\nos.environ.setdefault("R_SETDEFAULT", "1")\n',
    "vllm/a/pop.py": 'import os\nold = os.environ.pop("R_POP_USED", None)\nos.environ.pop("W_POP_DROPPED", None)\n',
    "vllm/a/is_set.py": 'from vllm import envs\nif envs.is_set("R_IS_SET"):\n    pass\n',
    "vllm/a/const.py": 'import os\nNAME = "R_CONSTANT"\nx = os.environ.get(NAME)\n',
    "vllm/a/ifexp.py": 'import os\nn = "R_IFEXP_A" if flag else "R_IFEXP_B"\nx = os.environ.get(n)\n',
    "vllm/a/loop.py": 'import os\nfor k in ("R_LOOP_A", "R_LOOP_B"):\n    x = os.environ.get(k)\nD = {"R_LOOP_C": 1}\nold = {k: os.environ.get(k) for k in D}\n',
    "vllm/a/alias.py": 'import os\ndef f(environ=None):\n    env = os.environ if environ is None else environ\n    return env.get("R_ALIAS")\n',
    "vllm/a/write.py": 'import os\nos.environ["W_ONLY_WRITTEN"] = "1"\ndel os.environ["W_DELETED"]\n',
    "vllm/a/comm.py": 'pins = {"NCCL_PROTO": "Simple"}\nchild = {}\nchild.setdefault("UCX_TLS", "rc")\n',
    "vllm/a/envs_attr.py": 'from vllm import envs\nx = envs.VLLM_A\n',
    "vllm/platforms/rocm.py": 'import os\nx = os.environ.get("R_PLATFORM_MODULE")\n',
    "csrc/k.cu": 'const char* a = std::getenv("R_CPP_STD");\nconst char* b = getenv("R_CPP_PLAIN");\n'
                 'constexpr const char* kName = "R_CPP_CONST";\nconst char* c = std::getenv(kName);\n',
    "rust/src/server/src/x.rs": 'const N: &str = "R_RUST_CONST";\nfn f() { std::env::var("R_RUST_VAR"); env::var_os(N); }\n'
                                '#[cfg(test)]\nmod tests { fn t() { std::env::var("W_RUST_TEST"); } }\n',
    # A clap attribute reads its variable too; a commented-out one and one in test code do not.
    "rust/src/cmd/src/cli.rs": '#[derive(Parser)]\nstruct A {\n    #[arg(long, env = "R_CLAP_ENV")]\n    a: String,\n'
                               '    #[arg(long, /* env = "W_CLAP_BLOCK_COMMENT" */)]\n    b: String,\n'
                               '    // env = "W_CLAP_LINE_COMMENT",\n    c: String,\n}\n'
                               '#[cfg(test)]\nmod t { #[arg(env = "W_CLAP_TEST")] x: u8 }\n',
    # EXCLUDED: separate commands and build steps, never the serving process.
    "vllm/collect_env.py": 'import os\nx = os.environ.get("X_COLLECT_ENV")\n',
    "vllm/benchmarks/b.py": 'import os\nx = os.environ.get("X_BENCHMARKS")\n',
    "vllm/entrypoints/cli/openai.py": 'import os\nx = os.environ.get("X_CLI_CLIENT")\n',
    "rust/src/bench/src/b.rs": 'fn f() { std::env::var("X_RUST_BENCH"); }\n',
    "rust/proto/build.rs": 'fn f() { std::env::var("X_BUILD_RS"); }\n',
    "csrc/gen.py": 'import os\nx = os.environ.get("X_CSRC_GENERATOR")\n',
    "tests/t.py": 'import os\nx = os.environ.get("X_TESTS")\n',
    "setup.py": 'import os\nx = os.environ.get("X_SETUP")\n',
}
READ_NAMES = sorted(["R_ENVIRON_GET", "R_OS_GETENV", "R_IMPORTED_GET", "R_IMPORTED_GETENV", "R_SUBSCRIPT",
                     "R_IN", "R_NOT_IN", "R_SETDEFAULT", "R_POP_USED", "R_IS_SET", "R_CONSTANT",
                     "R_IFEXP_A", "R_IFEXP_B", "R_ALIAS", "R_LOOP_A", "R_LOOP_B", "R_LOOP_C", "R_PLATFORM_MODULE",
                     "R_CPP_STD", "R_CPP_PLAIN", "R_CPP_CONST", "R_RUST_CONST", "R_RUST_VAR", "R_CLAP_ENV",
                     "NCCL_PROTO", "UCX_TLS"])

CONFIG = ["block_size", "chat_template", "enable_log_requests", "headless",
          "kv_transfer_config.kv_connector", "max_num_seqs", "model_tag", "port",
          "speculative_config.method", "speculative_config.num_speculative_tokens"]
ENV = ["NCCL_MAX_CTAS", "SOME_OTHER", "VLLM_A", "VLLM_B"]


def entry():
    return {"status": "not_modelled", "evidence": {"issue": "inference-sim/inference-sim#2481"},
            "estimation": {"rule": "none"}}


class GenFieldsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = self.tmp.name
        for path, body in FILES.items():
            p = os.path.join(self.src, path)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write(textwrap.dedent(body))
        self.status = {"engine_version": "0.32.0", "fields": {}}
        for n in CONFIG:
            self.status["fields"]["config:" + n] = entry()
        for n in ENV:
            self.status["fields"]["env:" + n] = entry()
        self.status_path = os.path.join(self.src, "status.json")
        self.write_status()

    def tearDown(self):
        self.tmp.cleanup()

    def write_status(self):
        with open(self.status_path, "w") as f:
            json.dump(self.status, f)

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = gen_fields.main(list(args))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_config_names_are_engine_args_expanded_into_their_config_classes(self):
        self.assertEqual(gen_fields.config_names(self.src), CONFIG)

    def test_a_config_class_has_the_fields_of_its_config_base_classes(self):
        # #2779: vLLM v0.35.0rc0 declares KVEventsConfig(PublisherConfig, _KVEventsToggle) with no
        # field of its own; its fields are the bases'. A base that is not a config class adds none.
        self.write({"vllm/config/kv_events.py": textwrap.dedent("""
            from vllm.config.utils import config
            class Plain:
                not_a_field: int = 0
            @config
            class PublisherConfig:
                endpoint: str = "tcp://*:5557"
                buffer_steps: int = 10_000
            @config
            class _KVEventsToggle:
                enable_kv_cache_events: bool = False
            @config
            class KVEventsConfig(PublisherConfig, _KVEventsToggle, Plain):
                buffer_steps: int = 5
        """)})
        with open(os.path.join(self.src, "vllm/engine/arg_utils.py"), encoding="utf-8") as f:
            au = f.read()
        self.write({"vllm/engine/arg_utils.py": au.replace(
            "    _hidden: int = 0\n", "    _hidden: int = 0\n    kv_events_config: KVEventsConfig | None = None\n").replace(
            '    parser.add_argument("--block-size")\n',
            '    parser.add_argument("--block-size")\n        parser.add_argument("--kv-events-config")\n')})
        got = [n for n in gen_fields.config_names(self.src) if n.startswith("kv_events_config.")]
        self.assertEqual(got, ["kv_events_config.buffer_steps", "kv_events_config.enable_kv_cache_events",
                               "kv_events_config.endpoint"])

    def test_base_class_fields_are_read_through_every_level_and_a_redeclared_field_keeps_its_new_annotation(self):
        # Review of #2780: a grandparent's fields reach the class, and a field the class declares
        # again keeps its place among the bases' fields with the class's own annotation.
        tree = ast.parse(textwrap.dedent("""
            class Grand:
                g: int = 0
                buffer_steps: int = 1
            class Parent(Grand):
                p: str = ""
            class Child(Parent):
                buffer_steps: float = 2.0
        """))
        classes = {c.name: c for c in tree.body if isinstance(c, ast.ClassDef)}
        got = [(n, ast.unparse(a) if isinstance(a, ast.AST) else a) for n, a in gen_fields.all_fields("Child", classes)]
        self.assertEqual([n for n, _ in got], ["g", "buffer_steps", "p"])
        self.assertEqual(dict(got)["buffer_steps"], "float")

    def test_a_base_class_cycle_is_refused_with_a_message(self):
        # Review of #2780: a textual cycle parses but cannot run; refuse it instead of a RecursionError.
        tree = ast.parse("class A(B):\n    a: int = 0\nclass B(A):\n    b: int = 0\n")
        classes = {c.name: c for c in tree.body if isinstance(c, ast.ClassDef)}
        with self.assertRaises(SystemExit) as e:
            gen_fields.all_fields("A", classes)
        self.assertIn("its own base class", str(e.exception))

    def test_env_names_are_envs_keys_literal_reads_and_communication_library_writes(self):
        self.assertEqual(gen_fields.env_names(self.src, []), ENV)

    def write(self, files):
        for path, body in files.items():
            p = os.path.join(self.src, path)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write(body)

    def reads(self, files):
        self.write(files)
        return gen_fields.literal_env_reads(self.src)

    def test_each_read_pattern_is_found_and_records_where(self):
        reads, dynamic = self.reads(READS)
        for name in READ_NAMES:
            with self.subTest(name=name):
                self.assertIn(name, reads)
        self.assertEqual(reads["R_SUBSCRIPT"], ["vllm/a/subscript.py:2"])
        self.assertEqual(reads["R_CPP_CONST"], ["csrc/k.cu:4"])
        self.assertEqual(reads["R_RUST_CONST"], ["rust/src/server/src/x.rs:2"])
        self.assertEqual(reads["R_CLAP_ENV"], ["rust/src/cmd/src/cli.rs:3"])
        self.assertEqual(dynamic, [])

    def test_a_variable_vllm_only_writes_is_not_a_read(self):
        reads, _ = self.reads(READS)
        for name in ("W_ONLY_WRITTEN", "W_DELETED", "W_POP_DROPPED", "W_RUST_TEST",
                     "W_CLAP_BLOCK_COMMENT", "W_CLAP_LINE_COMMENT", "W_CLAP_TEST"):
            self.assertNotIn(name, reads)

    def test_the_excluded_paths_and_only_those_are_skipped(self):
        reads, _ = self.reads(READS)
        for name in ("X_COLLECT_ENV", "X_BENCHMARKS", "X_CLI_CLIENT", "X_RUST_BENCH", "X_BUILD_RS",
                     "X_CSRC_GENERATOR", "X_TESTS", "X_SETUP"):
            self.assertNotIn(name, reads)
        names = {n for n in reads if n.startswith(("R_", "NCCL_", "UCX_", "SOME_"))}
        self.assertEqual(sorted(names), sorted(READ_NAMES + ["NCCL_MAX_CTAS", "SOME_OTHER"]))

    def test_a_module_named_for_another_platform_is_read(self):
        reads, _ = self.reads(READS)
        self.assertEqual(reads["R_PLATFORM_MODULE"], ["vllm/platforms/rocm.py:2"])

    def test_an_envs_attribute_that_is_not_a_key_stops_the_generator(self):
        self.write({"vllm/a/bad.py": "from vllm import envs\nx = envs.VLLM_NOT_A_KEY\n"})
        with self.assertRaises(SystemExit) as e:
            gen_fields.literal_env_reads(self.src)
        self.assertIn("envs.VLLM_NOT_A_KEY", str(e.exception))

    def test_a_dynamic_read_must_be_listed_and_its_names_are_added(self):
        self.write({"vllm/a/dyn.py": "import os\ndef f(name):\n    return os.environ.get(name)\n"})
        call = "vllm/a/dyn.py: os.environ.get(name)"
        with self.assertRaises(SystemExit) as e:
            gen_fields.env_names(self.src, [], {})
        self.assertIn(call, str(e.exception))
        names = gen_fields.env_names(self.src, [], {call: {"reason": "r", "names": ["R_TRACED"]}})
        self.assertIn("R_TRACED", names)
        with self.assertRaises(SystemExit) as e:
            gen_fields.env_names(self.src, [], {call: {"reason": "r"}, "vllm/gone.py: os.getenv(x)": {"reason": "r"}})
        self.assertIn("vllm/gone.py", str(e.exception))

    def test_output_is_sorted_by_name_then_source(self):
        code, out, _ = self.run_main(self.src, self.status_path)
        self.assertEqual(code, 0)
        doc = json.loads(out)
        keys = [(f["name"], f["source"]) for f in doc["fields"]]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(keys), len(CONFIG) + len(ENV))
        self.assertEqual(list(doc), ["kind", "engine", "fields"])
        self.assertEqual(list(doc["fields"][0]), ["name", "source", "status", "evidence", "estimation"])

    def test_check_fails_on_a_changed_file_and_passes_on_the_generated_one(self):
        _, out, _ = self.run_main(self.src, self.status_path)
        path = os.path.join(self.src, "fields.json")
        with open(path, "w") as f:
            f.write(out)
        self.assertEqual(self.run_main(self.src, self.status_path, "--check", path)[0], 0)
        with open(path, "w") as f:
            f.write(out.replace('"not_modelled"', '"modelled"', 1))
        code, diff, err = self.run_main(self.src, self.status_path, "--check", path)
        self.assertEqual(code, 1)
        self.assertIn("modelled", diff)
        self.assertIn("regenerate", err)

    def test_check_reads_the_gzipped_file(self):
        # fields.json is committed as fields.json.gz (SUB-13); --check names the plain path.
        _, out, _ = self.run_main(self.src, self.status_path)
        path = os.path.join(self.src, "fields.json")
        gen_fields.goldengz.store(path, out)
        self.assertFalse(os.path.exists(path))
        self.assertEqual(self.run_main(self.src, self.status_path, "--check", path)[0], 0)
        gen_fields.goldengz.store(path, out.replace('"not_modelled"', '"modelled"', 1))
        self.assertEqual(self.run_main(self.src, self.status_path, "--check", path)[0], 1)

    def test_write_as_is_written_after_the_source_for_every_field(self):
        _, out, _ = self.run_main(self.src, self.status_path)
        names = [(f["source"], f["name"]) for f in json.loads(out)["fields"]]
        # Each placement's keys are in reverse, so the order the test sees is the generator's.
        placed = {s + ":" + n: {"path": n, "in": "engine.env" if s == "env" else "engine"} for s, n in names}
        path = os.path.join(self.src, "wa.json")
        with open(path, "w") as f:
            json.dump({"generator": "test", "fields": placed}, f)
        code, out, _ = self.run_main(self.src, self.status_path, "--write-as", path)
        self.assertEqual(code, 0)
        for f in json.loads(out)["fields"]:
            self.assertEqual(list(f)[:3], ["name", "source", "write_as"])
            self.assertEqual(list(f["write_as"]), ["in", "path"])
            self.assertEqual(f["write_as"]["path"], f["name"])
        # A field the file does not place is refused, and so is a name vLLM does not read.
        gone = names[0][0] + ":" + names[0][1]
        missing = dict(placed)
        del missing[gone]
        with open(path, "w") as f:
            json.dump({"fields": missing}, f)
        code, _, _ = self.run_main(self.src, self.status_path, "--write-as", path)
        self.assertIn(gone, str(code))
        self.assertIn("go run ./cmd/writeas", str(code))
        with open(path, "w") as f:
            json.dump({"fields": dict(placed, **{"config:gone": {"in": "none"}})}, f)
        code, _, _ = self.run_main(self.src, self.status_path, "--write-as", path)
        self.assertIn("config:gone", str(code))

    def test_value_classes_are_written_after_the_evidence_for_a_modelled_field_and_for_no_other(self):
        self.status["fields"]["config:max_num_seqs"] = {
            "status": "modelled", "evidence": {"traces": ["a.json"]}, "estimation": {"rule": "none"}}
        self.write_status()
        vc = {"max_num_seqs": {"type": "numeric", "covered_classes": [1],
                               "thresholds": [{"closed": "above", "value": 8}]}}
        path = os.path.join(self.src, "vc.json")
        with open(path, "w") as f:
            json.dump({"fields": {"max_num_seqs": {"value_classes": vc["max_num_seqs"]}}}, f)
        code, out, _ = self.run_main(self.src, self.status_path, "--value-classes", path)
        self.assertEqual(code, 0)
        doc = json.loads(out)
        by = {f["name"]: f for f in doc["fields"]}
        self.assertEqual(list(by["max_num_seqs"]), ["name", "source", "status", "evidence", "value_classes", "estimation"])
        self.assertEqual(list(by["max_num_seqs"]["value_classes"]), ["type", "thresholds", "covered_classes"])
        self.assertEqual(list(by["max_num_seqs"]["value_classes"]["thresholds"][0]), ["value", "closed"])
        self.assertNotIn("value_classes", by["block_size"])
        # A modelled field with no classes is refused.
        with open(path, "w") as f:
            json.dump({"fields": {}}, f)
        code, _, _ = self.run_main(self.src, self.status_path, "--value-classes", path)
        self.assertIn("max_num_seqs", str(code))

    def move_cli_args(self):
        old = os.path.join(self.src, "vllm/entrypoints/launchers/cli_args.py")
        new = os.path.join(self.src, "vllm/entrypoints/common/cli_args.py")
        os.makedirs(os.path.dirname(new), exist_ok=True)
        os.rename(old, new)

    def test_frontend_args_are_read_where_the_release_keeps_cli_args(self):
        # v0.33.0 moved cli_args.py from vllm/entrypoints/launchers/ to vllm/entrypoints/common/.
        self.move_cli_args()
        self.assertEqual(gen_fields.config_names(self.src), CONFIG)

    def test_frontend_args_are_read_wherever_the_commit_keeps_cli_args(self):
        old = os.path.join(self.src, "vllm/entrypoints/launchers/cli_args.py")
        new = os.path.join(self.src, "vllm/entrypoints/serve/deep/cli_args.py")
        os.makedirs(os.path.dirname(new))
        os.rename(old, new)
        # A cli_args.py that does not define FrontendArgs is not the one.
        self.write({"vllm/entrypoints/other/cli_args.py": "def helper():\n    pass\n"})
        self.assertEqual(gen_fields.config_names(self.src), CONFIG)

    def test_a_tree_with_no_or_two_cli_args_stops_the_generator(self):
        self.write({"vllm/entrypoints/common/cli_args.py": "class FrontendArgs:\n    port: int = 1\n"})
        with self.assertRaises(SystemExit) as e:
            gen_fields.config_names(self.src)
        self.assertIn("exactly one", str(e.exception))
        os.remove(os.path.join(self.src, "vllm/entrypoints/common/cli_args.py"))
        os.remove(os.path.join(self.src, "vllm/entrypoints/launchers/cli_args.py"))
        with self.assertRaises(SystemExit) as e:
            gen_fields.config_names(self.src)
        self.assertIn("none", str(e.exception))

    # v0.33.0's Rust front end reads variables through a closure it passes to a method
    # (rust/src/cmd/src/cli.rs:636-661, 951) and through a helper's &str parameter
    # (rust/src/text/src/lower/token_ids.rs:63-82).
    RUST_FORWARD = (
        "struct Args { k: Vec<String> }\n"
        "impl Args {\n"
        "    fn apply_env_fallbacks(\n"
        "        &mut self,\n"
        "        lookup: impl Fn(&str) -> Option<String>,\n"
        "    ) -> Result<(), String> {\n"
        "        if let Some(v) = lookup(\"R_FWD_A\") { self.k.push(v); }\n"
        "        // lookup(\"W_FWD_COMMENT\")\n"
        "        if let Some(v) = lookup(\"R_FWD_B\") { self.k.push(v); }\n"
        "        Ok(())\n"
        "    }\n"
        "}\n"
        "fn parse(mut args: Args) -> Result<Args, String> {\n"
        "    args.apply_env_fallbacks(|name| std::env::var(name).ok())?;\n"
        "    Ok(args)\n"
        "}\n")
    RUST_PARAM = (
        "const LIMIT_ENV: &str = \"R_PARAM_CONST\";\n"
        "fn env_limit(name: &str, default: usize) -> usize {\n"
        "    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)\n"
        "}\n"
        "fn a() -> usize { env_limit(LIMIT_ENV, 1) }\n"
        "fn b() -> usize {\n"
        "    env_limit(\n"
        "        \"R_PARAM_LITERAL\",\n"
        "        2,\n"
        "    )\n"
        "}\n")

    def test_a_rust_closure_that_forwards_to_the_environment_reads_each_literal_it_is_called_with(self):
        reads, _ = self.reads({"rust/src/cmd/src/fwd.rs": self.RUST_FORWARD})
        self.assertEqual(reads["R_FWD_A"], ["rust/src/cmd/src/fwd.rs:7"])
        self.assertEqual(reads["R_FWD_B"], ["rust/src/cmd/src/fwd.rs:9"])
        self.assertNotIn("W_FWD_COMMENT", reads)
        self.assertNotIn("name", reads)

    def test_a_forwarded_lookup_called_with_a_variable_stops_the_generator(self):
        with self.assertRaises(SystemExit) as e:
            self.reads({"rust/src/cmd/src/fwd.rs": self.RUST_FORWARD.replace('lookup(\"R_FWD_B\")', "lookup(other)")})
        self.assertIn("fwd.rs:9", str(e.exception))

    def test_a_rust_read_through_a_str_parameter_reads_what_each_call_passes(self):
        reads, _ = self.reads({"rust/src/text/src/lim.rs": self.RUST_PARAM})
        self.assertEqual(reads["R_PARAM_CONST"], ["rust/src/text/src/lim.rs:5"])
        self.assertEqual(reads["R_PARAM_LITERAL"], ["rust/src/text/src/lim.rs:7"])

    def test_a_str_parameter_read_whose_call_passes_a_variable_stops_the_generator(self):
        with self.assertRaises(SystemExit) as e:
            self.reads({"rust/src/text/src/lim.rs": self.RUST_PARAM.replace("env_limit(LIMIT_ENV, 1)", "env_limit(s, 1)")})
        self.assertIn("lim.rs:5", str(e.exception))

    def test_a_field_vllm_reads_without_a_status_is_refused(self):
        del self.status["fields"]["config:block_size"]
        self.write_status()
        code, _, _ = self.run_main(self.src, self.status_path)
        self.assertIn("config:block_size", str(code))

    def test_a_status_for_a_name_vllm_does_not_read_is_refused(self):
        self.status["fields"]["config:gone"] = entry()
        self.write_status()
        code, _, _ = self.run_main(self.src, self.status_path)
        self.assertIn("config:gone", str(code))

    def test_an_extra_config_name_is_listed_as_a_config_field(self):
        self.status["extra_config"] = {"vllm_build": "the build a pool runs"}
        self.status["fields"]["config:vllm_build"] = entry()
        self.write_status()
        code, out, _ = self.run_main(self.src, self.status_path)
        self.assertEqual(code, 0)
        self.assertIn(("vllm_build", "config"), [(f["name"], f["source"]) for f in json.loads(out)["fields"]])
        # Without its status entry it is refused, as a name vLLM reads is.
        del self.status["fields"]["config:vllm_build"]
        self.write_status()
        self.assertIn("config:vllm_build", str(self.run_main(self.src, self.status_path)[0]))

    def test_an_extra_config_name_the_pin_has_is_refused(self):
        self.status["extra_config"] = {"max_num_seqs": "listed twice"}
        self.write_status()
        code, _, _ = self.run_main(self.src, self.status_path)
        self.assertIn("max_num_seqs", str(code))
        self.assertIn("extra_config", str(code))


if __name__ == "__main__":
    unittest.main()
