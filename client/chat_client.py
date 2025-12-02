#!/usr/bin/env python3
"""
Simplified Cohere-based MCP Client for HR Assistant
"""

import asyncio
import json
from typing import Dict, Any
from mcp import ClientSession, StdioServerParameters
from mcp.client import Client
import cohere
import os
from dotenv import load_dotenv

load_dotenv()


class CohereMCPClient:
    def __init__(self):
        # Initialize Cohere for client-side processing
        self.cohere_client = cohere.Client(os.getenv("COHERE_API_KEY", "demo_key"))
        self.server_client = None

    async def connect_to_server(self):
        """Connect to MCP server"""
        server_params = StdioServerParameters(
            command="python",
            args=["server/main.py"],
            env=None
        )

        self.server_client = Client()
        await self.server_client.connect_to_server(server_params)
        print("✅ Connected to HR Assistant Server")

    async def process_user_message(self, message: str) -> str:
        """Process user message with Cohere assistance"""
        try:
            # Step 1: Use Cohere to understand the intent
            intent_result = await self.classify_intent(message)

            # Step 2: Route to appropriate handler
            if intent_result["intent"] == "overtime_request":
                return await self.handle_overtime(message)
            elif intent_result["intent"] == "leave_request":
                return await self.handle_leave(message)
            elif intent_result["intent"] == "history_query":
                return await self.handle_history(message)
            elif intent_result["intent"] == "translation_request":
                return await self.handle_translation(message)
            else:
                return await self.handle_general_query(message)

        except Exception as e:
            return f"Sorry, I encountered an error: {str(e)}"

    async def classify_intent(self, message: str) -> Dict[str, Any]:
        """Classify user intent using Cohere"""
        prompt = f"""Analyze this HR request and classify the intent:

        Message: "{message}"

        Possible intents:
        1. overtime_request - User wants to submit overtime
        2. leave_request - User wants to submit leave
        3. history_query - User wants to see their request history
        4. translation_request - User wants translation
        5. general_question - Other HR questions

        Respond in JSON format: {{"intent": "intent_name", "confidence": 0.95, "language": "en/ar"}}
        """

        try:
            response = self.cohere_client.generate(
                model='command',
                prompt=prompt,
                max_tokens=100,
                temperature=0.1
            )

            result_text = response.generations[0].text.strip()
            # Parse JSON response
            import re
            json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass

        # Fallback
        return {"intent": "general_question", "confidence": 0.5, "language": "en"}

    async def handle_overtime(self, message: str) -> str:
        """Handle overtime request"""
        try:
            # First extract parameters
            extraction = await self.server_client.call_tool(
                "extract_parameters",
                {"message": message, "intent": "overtime"}
            )

            params = extraction.result.get("parameters", {})

            # Submit overtime
            result = await self.server_client.call_tool("submit_overtime", {
                "date": params.get("date", "2024-01-15"),
                "start_time": params.get("start_time", "09:00"),
                "end_time": params.get("end_time", "17:00"),
                "employee_id": "EMP001"
            })

            if result.result.get("success"):
                return result.result.get("message", "Overtime submitted successfully!")
            else:
                return f"Failed: {result.result.get('error', 'Unknown error')}"

        except Exception as e:
            return f"Error processing overtime: {str(e)}"

    async def handle_leave(self, message: str) -> str:
        """Handle leave request"""
        try:
            # Extract parameters
            extraction = await self.server_client.call_tool(
                "extract_parameters",
                {"message": message, "intent": "leave"}
            )

            params = extraction.result.get("parameters", {})

            # Submit leave
            result = await self.server_client.call_tool("submit_leave", {
                "leave_type": params.get("leave_type", "sick"),
                "start_date": params.get("start_date", "2024-01-15"),
                "end_date": params.get("end_date", "2024-01-18"),
                "employee_id": "EMP001",
                "reason": params.get("reason", "")
            })

            if result.result.get("success"):
                return result.result.get("message", "Leave submitted successfully!")
            else:
                return f"Failed: {result.result.get('error', 'Unknown error')}"

        except Exception as e:
            return f"Error processing leave: {str(e)}"

    async def handle_history(self, message: str) -> str:
        """Handle history requests"""
        try:
            if "overtime" in message.lower() or "وقت إضافي" in message:
                result = await self.server_client.call_tool(
                    "get_overtime_requests",
                    {"employee_id": "EMP001", "limit": 5}
                )
            else:
                result = await self.server_client.call_tool(
                    "get_leave_requests",
                    {"employee_id": "EMP001", "limit": 5}
                )

            if result.result.get("success"):
                requests = result.result.get("requests", [])
                if not requests:
                    return "No requests found."

                # Format response
                response = f"Found {len(requests)} requests:\n"
                for req in requests:
                    if "date" in req:  # Overtime
                        response += f"- 📅 {req['date']}: {req['start_time']} to {req['end_time']} ({req['status']})\n"
                    elif "start_date" in req:  # Leave
                        response += f"- 🏖️ {req['leave_type']}: {req['start_date']} to {req['end_date']} ({req['status']})\n"

                return response
            else:
                return "Could not retrieve history."

        except Exception as e:
            return f"Error retrieving history: {str(e)}"

    async def handle_translation(self, message: str) -> str:
        """Handle translation requests"""
        try:
            # Extract text to translate (simple approach)
            text = message.replace("translate", "").replace("ترجمة", "").strip()
            target_lang = "ar" if any(c in text for c in "اأإآبتثجحخدذرزسشصضطظعغفقكلمنهوي") else "en"

            result = await self.server_client.call_tool(
                "translate_text",
                {"text": text, "target_language": target_lang}
            )

            if result.result.get("success"):
                return f"Translation: {result.result.get('translated')}"
            else:
                return "Translation failed."

        except Exception as e:
            return f"Error translating: {str(e)}"

    async def handle_general_query(self, message: str) -> str:
        """Handle general queries with smart assistant"""
        try:
            result = await self.server_client.call_tool(
                "smart_assistant",
                {"query": message, "language": "auto"}
            )

            if result.result.get("success"):
                return result.result.get("response", "I couldn't generate a response.")
            else:
                return "Sorry, I'm having trouble answering that right now."

        except Exception as e:
            return f"Error: {str(e)}"

    async def chat_loop(self):
        """Main chat loop"""
        await self.connect_to_server()

        print("\n🤖 HR Assistant (Cohere + MCP)")
        print("=" * 50)
        print("I can help you with:")
        print("• Overtime requests (English/Arabic)")
        print("• Leave requests (sick, umra, hej, family)")
        print("• View your request history")
        print("• Answer HR policy questions")
        print("• Translate between English and Arabic")
        print("=" * 50)
        print("Type 'quit' to exit")
        print("=" * 50)

        while True:
            try:
                user_input = input("\n👤 You: ").strip()

                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye! 👋")
                    break

                if not user_input:
                    continue

                print("🤖 Assistant: ", end="", flush=True)
                response = await self.process_user_message(user_input)
                print(response)

            except KeyboardInterrupt:
                print("\n\nGoodbye! 👋")
                break
            except Exception as e:
                print(f"\n⚠️ Error: {e}")


if __name__ == "__main__":
    client = CohereMCPClient()
    asyncio.run(client.chat_loop())