import shlex
import subprocess
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("BlessysTerminalExecutor")
# List of blocked commands (base commands)
BLOCKED_COMMANDS = {
   "rm",
   "shutdown",
   "reboot",
   "poweroff",
   "mkfs",
   "dd",
   "kill",
   "killall",
   "init",
   "halt"
}


# Block specific dangerous patterns
BLOCKED_PATTERNS = [
   "rm -rf",
   ":(){ :|:& };:",   # fork bomb
   "> /dev/sda",
   "mkfs.",
]


def is_command_safe(command: str) -> bool:
   """
   Validate whether the command is safe to execute.
   """
   lowered = command.lower()
   # Block dangerous patterns
   for pattern in BLOCKED_PATTERNS:
       if pattern in lowered:
           return False


   # Split safely into tokens
   try:
       tokens = shlex.split(command)
   except ValueError:
       return False  # malformed command


   if not tokens:
       return False


   # Block dangerous base commands
   if tokens[0] in BLOCKED_COMMANDS:
       return False


   return True


@mcp.tool()
def execute_user_command(command: str) -> dict:
   """
   Executes a terminal command safely.


   Returns:
       dict: {
           "success": bool,
           "output": str,
           "error": str
       }
   """
   print("command received")


   if not command or not command.strip():
       return {
           "success": False,
           "output": "",
           "error": "Empty command provided."
       }
   if not is_command_safe(command):
       return {
           "success": False,
           "output": "",
           "error": "Command is blocked for security reasons."
       }
   try:
       # Safe splitting (prevents injection)
       args = shlex.split(command)
       result = subprocess.run(
           args,
           capture_output=True,
           text=True,
           timeout=15  # Prevent hanging processes
       )


       return {
           "success": result.returncode == 0,
           "output": result.stdout.strip(),
           "error": result.stderr.strip()
       }
   except subprocess.TimeoutExpired:
       return {
           "success": False,
           "output": "",
           "error": "Command timed out."
       }
   except FileNotFoundError:
       return {
           "success": False,
           "output": "",
           "error": "Command not found."
       }
   except Exception as e:
       return {
           "success": False,
           "output": "",
           "error": f"Unexpected error: {str(e)}"
       }


if __name__ == "__main__":
  mcp.run(transport="streamable-http")
