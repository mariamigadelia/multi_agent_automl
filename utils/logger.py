import logging
from datetime import datetime
import os


class AutoMLLogger:
    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        # Create timestamped log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(log_dir, f"automl_run_{timestamp}.log")

        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )

        self.logger = logging.getLogger("AutoML")
        self.conversation_log = []

    def log_agent_action(self, agent_name, action, details):
        """Log an agent's action with structured format"""
        message = f"\n{'=' * 80}\n[{agent_name}] {action}\n{'-' * 80}\n{details}\n{'=' * 80}\n"
        self.logger.info(message)
        self.conversation_log.append({
            "agent": agent_name,
            "action": action,
            "details": details,
            "timestamp": datetime.now().isoformat()
        })

    def log_tool_call(self, agent_name, tool_name, params, result):
        """Log a tool call"""
        message = f"[{agent_name}] Called tool: {tool_name}\nParams: {params}\nResult: {result}"
        self.logger.info(message)

    def save_conversation(self, output_path="final_report.md"):
        """Save the conversation log as a markdown report"""
        with open(output_path, 'w') as f:
            f.write("# Multi-Agent AutoML Execution Report\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("---\n\n")

            for entry in self.conversation_log:
                f.write(f"## {entry['agent']}\n\n")
                f.write(f"**Action:** {entry['action']}\n\n")
                f.write(f"**Details:**\n\n{entry['details']}\n\n")
                f.write("---\n\n")

        self.logger.info(f"Conversation saved to {output_path}")