#!/usr/bin/env python3
"""
MCP Server for HR Assistant using Cohere
"""

import asyncio
import json
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional
import aiohttp
from mcp import Server
from mcp.server.models import Tool
from pydantic import BaseModel, Field
import cohere
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CohereMCPHRServer:
    def __init__(self):
        self.server = Server("hr-assistant-cohere-server")
        self.cohere_client = None
        self.init_cohere()
        self.setup_tools()
        self.init_database()

        # Configuration
        self.config = {
            "staffgateway_api": "https://api.staffgateway.com/v1",
            "database_path": "hr_requests.db"
        }

    def init_cohere(self):
        """Initialize Cohere client"""
        try:
            # Try to get API key from environment
            import os
            from dotenv import load_dotenv
            load_dotenv()

            api_key = os.getenv("COHERE_API_KEY")
            if not api_key:
                logger.warning("COHERE_API_KEY not found in environment. Using placeholder.")
                api_key = "demo_key"  # Will fail gracefully

            self.cohere_client = cohere.Client(api_key)
            logger.info("Cohere client initialized")

        except Exception as e:
            logger.error(f"Failed to initialize Cohere: {e}")
            self.cohere_client = None

    def init_database(self):
        """Initialize SQLite database"""
        conn = sqlite3.connect(self.config["database_path"])
        cursor = conn.cursor()

        # Create tables
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS overtime_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id TEXT,
                date TEXT,
                start_time TEXT,
                end_time TEXT,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                submitted_to_api BOOLEAN DEFAULT FALSE
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS leave_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id TEXT,
                leave_type TEXT,
                start_date TEXT,
                end_date TEXT,
                reason TEXT,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                submitted_to_api BOOLEAN DEFAULT FALSE
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                user_message TEXT,
                assistant_response TEXT,
                intent TEXT,
                language TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()
        logger.info("Database initialized successfully")

    async def classify_intent_cohere(self, message: str) -> Dict[str, Any]:
        """Use Cohere to classify user intent"""
        try:
            if not self.cohere_client:
                return {"intent": "general", "confidence": 1.0}

            prompt = f"""Classify this HR assistant message into one of these intents:
            1. overtime_request - When user wants to submit overtime
            2. leave_request - When user wants to submit leave
            3. history_query - When user asks for their request history
            4. general_question - General HR questions
            5. translation_request - When user asks for translation
            6. unknown - If none of the above

            Message: "{message}"

            Respond ONLY in JSON format: {{"intent": "intent_name", "confidence": 0.95, "language": "en/ar"}}
            """

            response = self.cohere_client.generate(
                model='command',
                prompt=prompt,
                max_tokens=100,
                temperature=0.1
            )

            # Parse JSON response
            result_text = response.generations[0].text.strip()
            if result_text.startswith('{'):
                return json.loads(result_text)
            else:
                # Extract JSON if there's extra text
                import re
                json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group())

        except Exception as e:
            logger.error(f"Intent classification failed: {e}")

        # Fallback: simple keyword matching
        return self.fallback_intent_classification(message)

    def fallback_intent_classification(self, message: str) -> Dict[str, Any]:
        """Fallback intent classification using keywords"""
        message_lower = message.lower()

        # Check for Arabic characters
        has_arabic = any('\u0600' <= char <= '\u06FF' for char in message)
        language = "ar" if has_arabic else "en"

        # Arabic keywords
        arabic_keywords = {
            "overtime_request": ["وقت إضافي", "وقت اضافي", "اوقات اضافية"],
            "leave_request": ["إجازة", "اجازة", "إجازات", "عطلة"],
            "history_query": ["تاريخ", "سجل", "عرض", "طلباتي"],
            "general_question": ["سياسة", "قاعدة", "كيف", "ماذا", "لماذا"]
        }

        # English keywords
        english_keywords = {
            "overtime_request": ["overtime", "extra time", "over time"],
            "leave_request": ["leave", "vacation", "day off", "holiday"],
            "history_query": ["history", "show my", "my requests", "past"],
            "general_question": ["policy", "how to", "what is", "can i"]
        }

        keywords = arabic_keywords if has_arabic else english_keywords

        for intent, keyword_list in keywords.items():
            if any(keyword in message_lower for keyword in keyword_list):
                return {
                    "intent": intent,
                    "confidence": 0.8,
                    "language": language
                }

        return {"intent": "general_question", "confidence": 0.5, "language": language}

    def setup_tools(self):
        """Register all MCP tools"""

        # Overtime Tools
        @self.server.tool()
        async def submit_overtime(
                date: str = Field(description="Date for overtime in YYYY-MM-DD format"),
                start_time: str = Field(description="Start time in HH:MM format"),
                end_time: str = Field(description="End time in HH:MM format"),
                employee_id: str = Field(default="EMP001", description="Employee ID")
        ) -> Dict[str, Any]:
            """
            Submit an overtime request. Works with both English and Arabic inputs.

            Examples:
            - "I need to submit overtime for Jan 15 from 9 AM to 5 PM"
            - "أريد تقديم طلب وقت إضافي ليوم ١٥ يناير من ٩ صباحا إلى ٥ مساء"
            """
            return await self._handle_overtime_submission({
                "date": date,
                "start_time": start_time,
                "end_time": end_time,
                "employee_id": employee_id
            })

        @self.server.tool()
        async def get_overtime_requests(
                employee_id: str = Field(default="EMP001", description="Employee ID"),
                limit: int = Field(default=10, description="Number of records to return")
        ) -> Dict[str, Any]:
            """
            Get overtime request history for an employee.

            Examples:
            - "Show my overtime requests"
            - "عرض طلبات الوقت الإضافي الخاصة بي"
            """
            return await self._get_overtime_history(employee_id, limit)

        # Leave Tools
        @self.server.tool()
        async def submit_leave(
                leave_type: str = Field(description="Type of leave: sick, umra, hej, family_issue"),
                start_date: str = Field(description="Start date in YYYY-MM-DD format"),
                end_date: str = Field(description="End date in YYYY-MM-DD format"),
                employee_id: str = Field(default="EMP001", description="Employee ID"),
                reason: str = Field(default="", description="Reason for leave")
        ) -> Dict[str, Any]:
            """
            Submit a leave request. Supports multiple leave types in English and Arabic.

            Examples:
            - "I need sick leave from Jan 15 to Jan 18"
            - "أريد إجازة مرضية من ١٥ يناير إلى ١٨ يناير"
            """
            return await self._handle_leave_submission({
                "leave_type": leave_type,
                "start_date": start_date,
                "end_date": end_date,
                "employee_id": employee_id,
                "reason": reason
            })

        @self.server.tool()
        async def get_leave_requests(
                employee_id: str = Field(default="EMP001", description="Employee ID"),
                limit: int = Field(default=10, description="Number of records to return")
        ) -> Dict[str, Any]:
            """
            Get leave request history for an employee.

            Examples:
            - "Show my leave history"
            - "عرض تاريخ إجازاتي"
            """
            return await self._get_leave_history(employee_id, limit)

        # Smart Assistant Tool (Using Cohere)
        @self.server.tool()
        async def smart_assistant(
                query: str = Field(description="User's question or request"),
                language: str = Field(default="auto", description="Language: en, ar, or auto")
        ) -> Dict[str, Any]:
            """
            Smart assistant for HR-related questions using Cohere AI.
            Handles both English and Arabic naturally.

            Examples:
            - "What's our company's overtime policy?"
            - "ما هي سياسة الإجازات في الشركة؟"
            - "smart assistant help me"
            - "مساعد ذكي ساعدني"
            """
            return await self._handle_smart_assistant(query, language)

        # Translation Tool (Using Cohere)
        @self.server.tool()
        async def translate_text(
                text: str = Field(description="Text to translate"),
                target_language: str = Field(default="en", description="Target language: en or ar")
        ) -> Dict[str, Any]:
            """
            Translate text between English and Arabic using Cohere.

            Examples:
            - "Translate 'overtime request' to Arabic"
            - "ترجمة 'طلب إجازة' إلى الإنجليزية"
            """
            return await self._translate_with_cohere(text, target_language)

        # Parameter Extraction Tool
        @self.server.tool()
        async def extract_parameters(
                message: str = Field(description="User message to extract parameters from"),
                intent: str = Field(description="Intent: overtime or leave")
        ) -> Dict[str, Any]:
            """
            Extract parameters from natural language messages.

            Examples:
            - "Extract date and time from 'I need overtime tomorrow from 9 to 5'"
            - "استخرج التواريخ من 'أحتاج إجازة من ١٥ إلى ١٨ يناير'"
            """
            return await self._extract_parameters_cohere(message, intent)

    async def _handle_overtime_submission(self, data: Dict) -> Dict[str, Any]:
        """Process overtime submission"""
        try:
            # Save to database
            conn = sqlite3.connect(self.config["database_path"])
            cursor = conn.cursor()

            cursor.execute('''
                INSERT INTO overtime_requests 
                (employee_id, date, start_time, end_time, status)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                data["employee_id"],
                data["date"],
                data["start_time"],
                data["end_time"],
                'pending'
            ))

            request_id = cursor.lastrowid

            # Submit to StaffGateway API
            api_success = False
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                            f"{self.config['staffgateway_api']}/overtime",
                            json={
                                "employeeId": data["employee_id"],
                                "date": data["date"],
                                "startTime": data["start_time"],
                                "endTime": data["end_time"]
                            },
                            timeout=10
                    ) as response:
                        if response.status == 200:
                            api_success = True
                            cursor.execute(
                                "UPDATE overtime_requests SET submitted_to_api = TRUE WHERE id = ?",
                                (request_id,)
                            )
            except Exception as e:
                logger.error(f"API submission failed: {e}")

            conn.commit()
            conn.close()

            return {
                "success": True,
                "message": "✅ Overtime request submitted successfully!",
                "arabic_message": "✅ تم تقديم طلب الوقت الإضافي بنجاح!",
                "request_id": request_id,
                "api_submission": api_success,
                "details": data
            }

        except Exception as e:
            logger.error(f"Error submitting overtime: {e}")
            return {
                "success": False,
                "error": str(e),
                "arabic_error": f"خطأ: {str(e)}"
            }

    async def _handle_leave_submission(self, data: Dict) -> Dict[str, Any]:
        """Process leave submission"""
        try:
            # Map leave types
            leave_type_mapping = {
                "sick": {"en": "sick leave", "ar": "إجازة مرضية"},
                "مرضى": {"en": "sick leave", "ar": "إجازة مرضية"},
                "umra": {"en": "umra leave", "ar": "إجازة عمرة"},
                "عمرة": {"en": "umra leave", "ar": "إجازة عمرة"},
                "hej": {"en": "hajj leave", "ar": "إجازة حج"},
                "حج": {"en": "hajj leave", "ar": "إجازة حج"},
                "family_issue": {"en": "family leave", "ar": "إجازة عائلية"},
                "مشكلة عائلية": {"en": "family leave", "ar": "إجازة عائلية"}
            }

            leave_type_key = data["leave_type"].lower()
            mapped_type = leave_type_mapping.get(leave_type_key,
                                                 {"en": data["leave_type"], "ar": data["leave_type"]})

            # Save to database
            conn = sqlite3.connect(self.config["database_path"])
            cursor = conn.cursor()

            cursor.execute('''
                INSERT INTO leave_requests 
                (employee_id, leave_type, start_date, end_date, reason, status)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                data["employee_id"],
                mapped_type["en"],
                data["start_date"],
                data["end_date"],
                data["reason"],
                'pending'
            ))

            request_id = cursor.lastrowid

            # Submit to StaffGateway API
            api_success = False
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                            f"{self.config['staffgateway_api']}/leave",
                            json={
                                "employeeId": data["employee_id"],
                                "leaveType": mapped_type["en"],
                                "startDate": data["start_date"],
                                "endDate": data["end_date"],
                                "reason": data["reason"]
                            },
                            timeout=10
                    ) as response:
                        if response.status == 200:
                            api_success = True
                            cursor.execute(
                                "UPDATE leave_requests SET submitted_to_api = TRUE WHERE id = ?",
                                (request_id,)
                            )
            except Exception as e:
                logger.error(f"API submission failed: {e}")

            conn.commit()
            conn.close()

            return {
                "success": True,
                "message": f"✅ {mapped_type['en'].title()} request submitted successfully!",
                "arabic_message": f"✅ تم تقديم طلب {mapped_type['ar']} بنجاح!",
                "request_id": request_id,
                "api_submission": api_success,
                "details": data
            }

        except Exception as e:
            logger.error(f"Error submitting leave: {e}")
            return {
                "success": False,
                "error": str(e),
                "arabic_error": f"خطأ: {str(e)}"
            }

    async def _handle_smart_assistant(self, query: str, language: str = "auto") -> Dict[str, Any]:
        """Handle smart assistant queries using Cohere"""
        try:
            if not self.cohere_client:
                return await self._fallback_assistant(query, language)

            # Detect language if auto
            if language == "auto":
                language = self._detect_language(query)

            # Create context-aware prompt
            prompt = f"""You are a helpful HR assistant for a company. 
            Answer the user's question in a clear, professional manner.

            Available information:
            - Overtime policy: Must be approved 24h in advance. Rate: 1.5x on weekdays, 2x on weekends.
            - Leave policy: Annual leave: 21 days. Sick leave: 10 days with medical certificate.
            - Umra/Hajj leave: 15 days per year.
            - Family leave: 7 days for emergencies.

            User question ({language}): {query}

            Answer in {language}:"""

            response = self.cohere_client.generate(
                model='command',
                prompt=prompt,
                max_tokens=500,
                temperature=0.7,
                preamble="You are a bilingual HR assistant that answers in the same language as the question."
            )

            answer = response.generations[0].text.strip()

            # Save conversation
            self._save_conversation(query, answer, "smart_assistant", language)

            return {
                "success": True,
                "response": answer,
                "language": language,
                "is_ai_generated": True
            }

        except Exception as e:
            logger.error(f"Smart assistant failed: {e}")
            return await self._fallback_assistant(query, language)

    async def _fallback_assistant(self, query: str, language: str) -> Dict[str, Any]:
        """Fallback assistant when Cohere is unavailable"""
        # Simple rule-based responses
        responses = {
            "en": {
                "overtime policy": "Overtime must be approved 24 hours in advance. Rate: 1.5x on weekdays, 2x on weekends.",
                "leave policy": "Annual leave: 21 days. Sick leave: 10 days with medical certificate. Umra/Hajj: 15 days.",
                "how to submit": "You can submit requests by saying: 'I need overtime on [date] from [time] to [time]' or 'I need [type] leave from [date] to [date]'",
                "default": "I'm your HR assistant. I can help you submit overtime or leave requests, or answer HR policy questions."
            },
            "ar": {
                "overtime policy": "يجب الموافقة على الوقت الإضافي قبل 24 ساعة. المعدل: 1.5x في أيام الأسبوع، 2x في عطلات نهاية الأسبوع.",
                "leave policy": "الإجازة السنوية: 21 يوم. الإجازة المرضية: 10 أيام بشهادة طبية. العمرة/الحج: 15 يوم.",
                "how to submit": "يمكنك تقديم الطلبات بقول: 'أحتاج وقت إضافي في [تاريخ] من [وقت] إلى [وقت]' أو 'أحتاج إجازة [نوع] من [تاريخ] إلى [تاريخ]'",
                "default": "أنا مساعدك للموارد البشرية. يمكنني مساعدتك في تقديم طلبات الوقت الإضافي أو الإجازات، أو الإجابة على أسئلة السياسات."
            }
        }

        query_lower = query.lower()
        lang = language if language in ["en", "ar"] else self._detect_language(query)

        for key, response in responses[lang].items():
            if key != "default" and any(word in query_lower for word in key.split()):
                return {
                    "success": True,
                    "response": response,
                    "language": lang,
                    "is_ai_generated": False
                }

        return {
            "success": True,
            "response": responses[lang]["default"],
            "language": lang,
            "is_ai_generated": False
        }

    async def _translate_with_cohere(self, text: str, target_language: str) -> Dict[str, Any]:
        """Translate text using Cohere"""
        try:
            if not self.cohere_client:
                return self._simple_translation(text, target_language)

            prompt = f"""Translate this text to {target_language.upper()}.
            Text: "{text}"

            Translation:"""

            response = self.cohere_client.generate(
                model='command',
                prompt=prompt,
                max_tokens=100,
                temperature=0.3
            )

            translation = response.generations[0].text.strip()

            return {
                "success": True,
                "original": text,
                "translated": translation,
                "target_language": target_language
            }

        except Exception as e:
            logger.error(f"Translation failed: {e}")
            return self._simple_translation(text, target_language)

    def _simple_translation(self, text: str, target_language: str) -> Dict[str, Any]:
        """Simple dictionary-based translation fallback"""
        translations = {
            "overtime": {"en": "overtime", "ar": "وقت إضافي"},
            "leave": {"en": "leave", "ar": "إجازة"},
            "sick": {"en": "sick", "ar": "مرضى"},
            "request": {"en": "request", "ar": "طلب"},
            "submitted": {"en": "submitted", "ar": "تم التقديم"},
            "successfully": {"en": "successfully", "ar": "بنجاح"},
            "time": {"en": "time", "ar": "وقت"},
            "date": {"en": "date", "ar": "تاريخ"},
        }

        # Simple word-by-word translation
        words = text.lower().split()
        translated_words = []

        for word in words:
            if word in translations:
                translated_words.append(translations[word][target_language])
            else:
                translated_words.append(word)

        return {
            "success": True,
            "original": text,
            "translated": " ".join(translated_words),
            "target_language": target_language,
            "is_fallback": True
        }

    async def _extract_parameters_cohere(self, message: str, intent: str) -> Dict[str, Any]:
        """Extract parameters using Cohere"""
        try:
            if not self.cohere_client:
                return self._simple_parameter_extraction(message, intent)

            if intent == "overtime":
                prompt = f"""Extract parameters from this overtime request:
                Message: "{message}"

                Extract as JSON with: date (YYYY-MM-DD), start_time (HH:MM), end_time (HH:MM)
                If date is relative (tomorrow, next Monday), calculate actual date. Today is {datetime.now().date()}.

                JSON:"""
            else:  # leave
                prompt = f"""Extract parameters from this leave request:
                Message: "{message}"

                Extract as JSON with: leave_type (sick, umra, hej, family_issue), 
                start_date (YYYY-MM-DD), end_date (YYYY-MM-DD), reason (if mentioned)

                JSON:"""

            response = self.cohere_client.generate(
                model='command',
                prompt=prompt,
                max_tokens=200,
                temperature=0.1
            )

            result_text = response.generations[0].text.strip()
            import re
            json_match = re.search(r'\{.*\}', result_text, re.DOTALL)

            if json_match:
                params = json.loads(json_match.group())
                return {"success": True, "parameters": params}

        except Exception as e:
            logger.error(f"Parameter extraction failed: {e}")

        return self._simple_parameter_extraction(message, intent)

    def _simple_parameter_extraction(self, message: str, intent: str) -> Dict[str, Any]:
        """Simple regex-based parameter extraction"""
        import re

        if intent == "overtime":
            # Extract date patterns
            date_patterns = [
                r'(\d{4}-\d{2}-\d{2})',
                r'(\d{2}/\d{2}/\d{4})',
                r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}'
            ]

            # Extract time patterns
            time_pattern = r'(\d{1,2}:\d{2})|(\d{1,2}\s*(?:AM|PM|am|pm))'

            dates = []
            for pattern in date_patterns:
                dates.extend(re.findall(pattern, message, re.IGNORECASE))

            times = re.findall(time_pattern, message, re.IGNORECASE)

            return {
                "success": True,
                "parameters": {
                    "date": dates[0] if dates else "2024-01-15",
                    "start_time": times[0][0] if times and times[0][0] else "09:00",
                    "end_time": times[1][0] if len(times) > 1 and times[1][0] else "17:00"
                },
                "is_fallback": True
            }

        else:  # leave
            # Simple extraction for leave
            leave_types = ["sick", "umra", "hej", "family_issue",
                           "مرضى", "عمرة", "حج", "مشكلة عائلية"]

            found_type = None
            for ltype in leave_types:
                if ltype in message.lower():
                    found_type = ltype
                    break

            return {
                "success": True,
                "parameters": {
                    "leave_type": found_type or "sick",
                    "start_date": "2024-01-15",
                    "end_date": "2024-01-18",
                    "reason": ""
                },
                "is_fallback": True
            }

    async def _get_overtime_history(self, employee_id: str, limit: int = 10) -> Dict[str, Any]:
        """Get overtime request history"""
        try:
            conn = sqlite3.connect(self.config["database_path"])
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            cursor.execute('''
                SELECT * FROM overtime_requests 
                WHERE employee_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            ''', (employee_id, limit))

            results = cursor.fetchall()
            conn.close()

            return {
                "success": True,
                "count": len(results),
                "requests": [dict(row) for row in results],
                "message": f"Found {len(results)} overtime requests",
                "arabic_message": f"تم العثور على {len(results)} طلب وقت إضافي"
            }

        except Exception as e:
            logger.error(f"Error getting overtime history: {e}")
            return {
                "success": False,
                "error": str(e)
            }

    async def _get_leave_history(self, employee_id: str, limit: int = 10) -> Dict[str, Any]:
        """Get leave request history"""
        try:
            conn = sqlite3.connect(self.config["database_path"])
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            cursor.execute('''
                SELECT * FROM leave_requests 
                WHERE employee_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            ''', (employee_id, limit))

            results = cursor.fetchall()
            conn.close()

            return {
                "success": True,
                "count": len(results),
                "requests": [dict(row) for row in results],
                "message": f"Found {len(results)} leave requests",
                "arabic_message": f"تم العثور على {len(results)} طلب إجازة"
            }

        except Exception as e:
            logger.error(f"Error getting leave history: {e}")
            return {
                "success": False,
                "error": str(e)
            }

    def _detect_language(self, text: str) -> str:
        """Simple language detection"""
        # Check for Arabic characters
        if any('\u0600' <= char <= '\u06FF' for char in text):
            return "ar"
        return "en"

    def _save_conversation(self, user_message: str, response: str,
                           intent: str, language: str):
        """Save conversation to database"""
        try:
            conn = sqlite3.connect(self.config["database_path"])
            cursor = conn.cursor()

            cursor.execute('''
                INSERT INTO conversation_history 
                (session_id, user_message, assistant_response, intent, language)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                f"session_{datetime.now().strftime('%Y%m%d')}",
                user_message,
                response,
                intent,
                language
            ))

            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to save conversation: {e}")

    async def run(self):
        """Run the MCP server"""
        logger.info("Starting Cohere-based MCP HR Assistant Server...")

        # Run the server
        async with self.server.run() as server:
            logger.info("Server is running and ready to accept connections")
            await asyncio.Future()  # Run forever


if __name__ == "__main__":
    server = CohereMCPHRServer()
    asyncio.run(server.run())