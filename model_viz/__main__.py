import argparse


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Visualise, steer, edit and tune models")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address; 0.0.0.0 is only for inside Docker (compose publishes it on 127.0.0.1)")
    parser.add_argument("--reload", action="store_true", help="auto-reload on code changes")
    args = parser.parse_args()

    print(f"modelViz-llm running at http://127.0.0.1:{args.port}")
    # Localhost by default: the app can read local file paths you type in.
    uvicorn.run("model_viz.api.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
