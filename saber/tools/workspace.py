import os
import subprocess
import logging

logger = logging.getLogger("SABER_WorkspaceTools")

def execute_bash(command: str, timeout: int = 15) -> str:
    """Executes a bash command and returns stdout or stderr."""
    try:
        # Security Note: This runs arbitrary commands on the host. 
        # For production, this should be isolated in a sandbox or container.
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout
        )
        if result.returncode == 0:
            return result.stdout.strip() if result.stdout else "Command executed successfully (no output)."
        else:
            return f"Error (Code {result.returncode}): {result.stderr.strip()}"
    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {timeout} seconds."
    except Exception as e:
        logger.error(f"Bash execution error: {e}")
        return f"Error: {str(e)}"

def read_file(filepath: str) -> str:
    """Reads the content of a local file."""
    try:
        path = os.path.abspath(filepath)
        if not os.path.exists(path):
            return f"Error: File '{filepath}' does not exist."
        if not os.path.isfile(path):
            return f"Error: '{filepath}' is not a file."
            
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
        return content
    except Exception as e:
        logger.error(f"Read file error: {e}")
        return f"Error: {str(e)}"

def write_file(filepath: str, content: str) -> str:
    """Writes content to a local file, creating directories if needed."""
    try:
        path = os.path.abspath(filepath)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"Success: Wrote {len(content)} characters to '{filepath}'."
    except Exception as e:
        logger.error(f"Write file error: {e}")
        return f"Error: {str(e)}"
