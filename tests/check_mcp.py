import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def check(executable, arguments):
    server = StdioServerParameters(command=executable, args=arguments)
    async with stdio_client(server) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            methods = {tool.name for tool in (await session.list_tools()).tools}
            assert {"describe", "inspect_data", "run_operation", "run_plan"} <= methods
            response = await session.call_tool("run_operation", {
                "operation": "quantile_loss", "arguments": {"residuals":[2,-2],"quantile":.75},
            })
            assert not response.isError, response
            result = response.structuredContent or json.loads(response.content[0].text)
            assert result["result"]["loss"] == [1.5,.5], result
            response = await session.call_tool("run_plan", {"steps": [
                {"id":"clean","operation":"clean","arguments":{"table":[{"x":1,"y":2},{"x":2,"y":4},{"x":3,"y":6}]}},
                {"id":"fit","operation":"ols","arguments":{
                    "table":{"$ref":"clean.data"},"features":["x"],"target":"y",
                }},
            ]})
            assert not response.isError, response
            result = response.structuredContent or json.loads(response.content[0].text)
            assert result["result"]["complete"], result
            assert abs(result["result"]["steps"]["fit"]["coefficients"]["x"]["estimate"]-2) < 1e-8
            print("MCP protocol and chained calculation OK")


if __name__ == "__main__":
    executable = str(Path(sys.argv[1]).resolve()) if len(sys.argv) > 1 else sys.executable
    asyncio.run(check(executable, ["mcp"] if len(sys.argv) > 1 else ["-m", "course_tool", "mcp"]))
