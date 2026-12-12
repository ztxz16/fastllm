import argparse
import json
from .util import make_normal_parser
import readline
import os

def save_defaults_to_json(parser, filename):
    # 获取所有参数的默认值
    defaults = {}

    # 添加位置参数的默认值
    for action in parser._actions:
        if not action.option_strings and action.dest != 'help':
            defaults[action.dest] = action.default if action.default is not None else ""
    if defaults["model"] == '':
        defaults["model"] = "Qwen/Qwen2-0.5B-Instruct"
    for action in parser._actions:
        # 跳过位置参数（没有option_strings的）
        if not action.option_strings or action.default == argparse.SUPPRESS:
            continue
            
        # 获取参数名（选择最长的选项名，去掉前面的--或-）
        name = max(action.option_strings, key=len).lstrip('-')
        if (name == 'low' or name == 'path'):
            continue
        if (name == 'device'):
            action.default = ""
        # 处理store_true类型的参数
        if action.const is True:
            defaults[name] = False  # store_true参数的默认值是False
        else:
            defaults[name] = action.default
    defaults["FASTLLM_ACTIVATE_NUMA"] = "OFF"
    defaults["FASTLLM_NUMA_THREADS"] = 27

    # 将字典转换为JSON并保存到文件
    import json
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(defaults, f, indent = 4, ensure_ascii = False)
    
    print("Create config to -> \"" + filename + "\"")

def args_parser():
    parser = argparse.ArgumentParser(description = "fastllm")
    subparsers = parser.add_subparsers(dest='command', help='子命令')

    # 创建共享的解析器
    shared_parser = make_normal_parser("fastllm", add_help = False)

    # 下载解析器
    from .util import make_download_parser
    download_parser = make_download_parser(add_help = False)

    # 打开终端部署向导
    tui_parser_ = subparsers.add_parser('tui', help = '终端部署向导')
    tui_parser_.add_argument('--plain', action = 'store_true', help = '使用普通问答模式，不启用curses界面')

    # 创建chat子命令（使用共享解析器）
    chat_parser_ = subparsers.add_parser('chat', parents = [shared_parser], help = '聊天模式')

    chat_parser_.add_argument('--prompt', help='单次文本请求（进程TP）')
    chat_parser_.add_argument('--max-new-tokens', type=int, default=32, help='最大生成token数（进程TP）')

    # 创建run子命令（使用相同的共享解析器）
    run_parser_ = subparsers.add_parser('run', parents = [shared_parser], help = '运行模式')

    run_parser_.add_argument('--prompt', help='单次文本请求（进程TP）')
    run_parser_.add_argument('--max-new-tokens', type=int, default=32, help='最大生成token数（进程TP）')

    # 创建benchmark子命令（使用相同的共享解析器）
    from .benchmark import add_benchmark_args
    benchmark_parser_ = subparsers.add_parser('benchmark', aliases = ['bench'],
                                              parents = [shared_parser],
                                              help = '性能测试模式')
    add_benchmark_args(benchmark_parser_)

    download_parser_ = subparsers.add_parser('download', parents = [download_parser], help = '下载模型')

    # 创建webui子命令（独立的解析器）
    webui_parser_ = subparsers.add_parser('webui', parents = [shared_parser], help='Web UI')
    webui_parser_.add_argument('--port', type = int, default = 1616, help = '端口号')
    webui_parser_.add_argument("--max_token", type = int, default = 4096, help = "输出最大token数")
    webui_parser_.add_argument("--think", type = str, default = "false", help = "if <think> lost")

    server_parser = shared_parser
    from .util import add_server_args
    add_server_args(server_parser)
    server_parser_ = subparsers.add_parser('serve', parents = [server_parser], help = 'api模式')
    serve_parser_ = subparsers.add_parser('server', parents = [server_parser], help = 'api模式')
    from .pd.cli import add_router, add_service_args
    add_service_args(server_parser_)
    add_service_args(serve_parser_)
    add_router(subparsers)

    config_parser_ = subparsers.add_parser('config', help = '创建配置文件')
    config_parser_.add_argument('file', nargs='?', help = '配置文件的路径')

    export_parser_ = subparsers.add_parser('export', parents = [shared_parser], help = '创建配置文件')
    export_parser_.add_argument('-o', '--output', type = str, required = True, help = '导出路径')

    subparsers.add_parser('collect-env', help = '收集运行环境信息')

    parser.add_argument('-v', '--version', action='store_true', help='输出版本号并退出')

    return parser

def main():
    args = args_parser().parse_args()
    if args.command == 'router':
        from .pd.cli import run_router
        return run_router(args)
    if args.command in ('serve', 'server') and (args.role != 'full' or args.router_managed):
        from .pd.cli import run_service
        return run_service(args)
    if (args.version):
        from . import __version__
        print("ftllm version: " + __version__)
        return
    if hasattr(args, 'tp_backend'):
        from .util import load_model_args
        load_model_args(args)
        from .weight_offload import resolve_backend
        resolve_backend(args)
        from .parallel_config import prepare_parallel_entry
        parallel_plan = prepare_parallel_entry(args, allow_preview=True)
        if parallel_plan is not None:
            print(json.dumps(parallel_plan, ensure_ascii=False, indent=2))
            return 0
        if args.tp_backend == 'process':
            if args.command in ('chat', 'run'):
                from .process_tp import run_chat
                return run_chat(args)
            if args.command in ('serve', 'server'):
                from .process_tp import run_server
                return run_server(args)
            raise ValueError('process TP currently supports chat/run/server/serve only')
        if args.tp_backend != 'thread':
            raise ValueError('tp_backend must be thread or process')
        if getattr(args, 'prompt', None) is not None or getattr(args, 'max_new_tokens', 32) != 32:
            raise ValueError('--prompt/--max-new-tokens currently require --tp_backend process')
    # 根据不同的子命令执行不同的操作
    if args.command is None:
        from .tui import FastllmTUI
        raise SystemExit(FastllmTUI())
    elif args.command == 'tui':
        from .tui import FastllmTUI
        raise SystemExit(FastllmTUI(plain = args.plain))
    elif args.command == 'config':
        file = args.file
        if not(file) or file == '':
            file = "config.json"
        if os.path.exists(file):
            choice = input("File '" + file + "' exists，replace it? (Y/N): ").strip().upper()
            if choice == 'Y':
                pass
            else:
                return
        save_defaults_to_json(make_normal_parser("fastllm", add_help = False), file)
    elif args.command in ('chat', 'run'):
        from .chat import fastllm_chat
        fastllm_chat(args)
    elif args.command in ('benchmark', 'bench'):
        from .benchmark import fastllm_benchmark
        fastllm_benchmark(args)
    elif args.command == "download":
        from .download import HFDDownloader
        HFDDownloader(args).run()
    elif args.command == 'webui':
        current_path = os.path.dirname(os.path.abspath(__file__))
        web_demo_path = os.path.join(current_path, 'web_demo.py')
        
        args_dict = vars(args)
        args_dict.pop('command', None)
        port = args_dict.pop('port', 1616)
        model = args_dict.pop('model', '')
        # Convert remaining arguments to command line format
        args_list = []
        if (model != ''):
            args_list.append(model)
        for key, value in args_dict.items():
            if value is not None:
                if isinstance(value, bool) and key not in ["think"]:
                    if value:
                        args_list.append(f"--{key}")
                elif key in ["moe_device"] and value != '':
                    args_list.append(f"--{key} \"{value}\"")
                elif value != '':
                    args_list.append(f"--{key} {value}")
        
        # Build the command
        cmd = f"streamlit run --server.port {port} {web_demo_path} --browser.gatherUsageStats false -- {' '.join(args_list)}"
        print(f"Running: {cmd}")
        os.system(cmd)
        return
    elif args.command in ('server', 'serve'):
        from .server import fastllm_server
        fastllm_server(args)
    elif args.command == 'export':
        from . import llm
        if (args.path == '' or args.path is None):
            args.path = args.model
        llm.export_llm_model_fromhf(path = args.path, dtype = args.dtype, moe_dtype = args.moe_dtype, lora = args.lora, output = args.output, dtype_config = args.dtype_config)
    elif args.command == 'collect-env':
        from .collect_env import main as collect_env_main
        collect_env_main()
    else:
        print("Invalid command: ", args.command)
        exit(0)

if __name__ == "__main__":
    raise SystemExit(main())
