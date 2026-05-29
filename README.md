# Agentic Testing Workflow README

This project uses **n8n** as the workflow orchestration platform and **MCP servers** as external tools for source-code analysis, test generation support, test execution, coverage collection, and report generation. The workflow can be used by entering source code directly into the **Chat Input** field in n8n.

## 1. Prerequisites

Before running the workflow, make sure the following tools are installed:

- Node.js / npm / npx
- uv
- n8n workflow JSON file shared with this project
- MCP server code provided with this project

Check whether `npx` is available:

```bash
npx --version
```

Check whether `uv` is available:

```bash
uv --version
```

If either command is not found, install the missing tool first.

## 2. Start n8n

Run n8n with `npx`:

```bash
npx n8n
```

After n8n starts successfully, open the local n8n page on website


## 3. Import the Shared Workflow JSON

In the n8n web interface:

1. Open **Workflows** and create a new workflow
2. Choose **Import from File** 
3. Select or paste the shared workflow JSON file.
4. Save the imported workflow.
5. Check whether the required credentials, API keys, and MCP tool settings are correctly configured.

## 4. MCP Server Configuration

The MCP servers are used by the workflow to provide deterministic tool functions, such as static analysis, test execution, coverage measurement, and benchmark execution.

Create and initialize a Python environment with `uv`:

```bash
uv python install
uv init 'workflow name'
```

Install the MCP dependency:

```bash
uv add "mcp[cli]"
```

Then copy the MCP server code provided for this project into the Python project directory. For example:

```text
python/
├── analysis_server.py
├── execution_server.py
```

Language Environment Check

Before running the workflow with code written in different programming languages, make sure the corresponding local testing environment is available. The workflow depends on these tools to compile, execute, and measure the generated tests.

For Python input, check that pytest is installed:

python --version
pytest --version

For Java input, check that Maven is installed:

java --version
mvn --version

For C++ input, check that g++, GoogleTest, and gcov are available:

g++ --version
gcov --version

GoogleTest must also be installed and accessible by the local compiler/linker environment.

In addition, the Analysis Server needs to know the local path of the source file. Therefore, before running the workflow, hard-code the local file path in the Analysis Server configuration or source code. This path should point to the file that will be analysed and passed into the workflow.


after this, run the required MCP server directly

```

## 5. How to Use the Workflow

After n8n and the MCP servers are running:

1. Open the imported workflow in n8n.
2. Open the chat input interface.
3. Type the source code directly into the **Chat Input** field.
4. The workflow will analyze the input code, generate test code, execute the tests, and return a structured report.





