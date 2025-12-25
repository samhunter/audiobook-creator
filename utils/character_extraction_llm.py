"""
Audiobook Creator
Copyright (C) 2025 Prakhar Sharma

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import asyncio
import re
import random
import json
import os
import traceback
from typing import List, Dict, Set, Tuple, Optional, Literal
from unittest import result
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.exceptions import ModelHTTPError
from utils.llm_utils import check_if_have_to_include_no_think_token, log_prompts
from utils.file_utils import write_jsons_to_jsonl_file, empty_file, write_json_to_file
import tiktoken
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

# Clear the debug log at the start of each session
with open("llm_prompt_debug.log", "w", encoding="utf-8") as f:
    f.write(f"--- New Session Started: {datetime.now()} ---\n")

## Set up detailed logging:
from pydantic_ai.models import Model, ModelResponse
from pydantic_ai.messages import ModelMessage
from typing import Sequence, Optional

class LoggingModel(Model):
    def __init__(self, wrapped_model: Model):
        self.wrapped_model = wrapped_model

    async def request(self, *args, **kwargs):
        # args[0] is usually the messages list
        messages = args[0] if len(args) > 0 else []
        
        # 1. LOG THE REQUEST
        try:
            with open("llm_prompt_debug.log", "a", encoding="utf-8") as f:
                f.write(f"\n{'='*20} INTERNAL API REQUEST {'='*20}\n")
                for m in messages:
                    # Safely handle different message object structures
                    role = getattr(m, 'role', 'unknown')
                    content = getattr(m, 'content', str(m))
                    f.write(f"ROLE: {role}\nCONTENT: {content}\n{'-'*20}\n")
                f.flush()
        except Exception as log_err:
            print(f"Logging Request Error: {log_err}")

        # 2. CALL THE ACTUAL MODEL
        response = await self.wrapped_model.request(*args, **kwargs)
        
        # 3. LOG THE RESPONSE
        try:
            with open("llm_prompt_debug.log", "a", encoding="utf-8") as f:
                f.write(f"\n{'*'*20} INTERNAL API RESPONSE {'*'*20}\n")
                # In Pydantic AI 1.18, we look at the 'parts' or just stringify the whole response
                f.write(f"RESPONSE OBJECT: {repr(response)}\n")
                f.write(f"{'='*60}\n")
                f.flush()
        except Exception as log_err:
            print(f"Logging Response Error: {log_err}")
        
        return response

    @property
    def model_name(self) -> str:
        return self.wrapped_model.model_name

    @property
    def system(self) -> str:
        return self.wrapped_model.system


### Configuration parameters
MAX_CONTEXT_WINDOW = int(os.environ.get("MAX_CONTEXT_WINDOW", "10240"))  # Total API context window
MAX_BATCH_TOKENS = int(os.environ.get("MAX_BATCH_TOKENS", "2000"))  # Tokens per batch (before overhead)
MAX_CONTEXT_TOKENS_PER_DIRECTION = int(os.environ.get("MAX_CONTEXT_TOKENS_PER_DIRECTION", "1000"))  # Tokens per direction
MAX_CONTEXT_LINES = 10  # Fallback line limit
TEMPERATURE = 0.2

PRESENCE_PENALTY = float(os.environ.get("PRESENCE_PENALTY", "0.6"))  # OpenAI-style
FREQUENCY_PENALTY = float(os.environ.get("FREQUENCY_PENALTY", "0.3"))  # OpenAI-style
REPEAT_PENALTY = float(os.environ.get("REPEAT_PENALTY", "1.1"))  # llama.cpp native (1.0 = off)

_TOKENIZER = None

def get_tokenizer():
    """
    Get or initialize the global tokenizer.
    Uses cl100k_base encoding (GPT-4/GPT-3.5) as a good approximation for most LLMs.
    """
    global _TOKENIZER
    if _TOKENIZER is None:
        try:
            # Use cl100k_base encoding (used by GPT-4, GPT-3.5-turbo, etc.)
            # Provides good approximation for most modern LLMs
            _TOKENIZER = tiktoken.get_encoding("cl100k_base")
            print("✅ Initialized tiktoken (cl100k_base) for token counting")
            print(f"📊 Token Configuration:")
            print(f"   API Context Window: {MAX_CONTEXT_WINDOW} tokens")
            print(f"🔄 Repetition Prevention:")
            print(f"   Presence: {PRESENCE_PENALTY} | Frequency: {FREQUENCY_PENALTY} | Repeat: {REPEAT_PENALTY}")
        except Exception as e:
            print(f"⚠️  Failed to initialize tokenizer: {e}")
    return _TOKENIZER

def count_tokens(text: str) -> int:
    """
    Count tokens in text using tiktoken. Returns 0 if tokenizer unavailable.
    Note: Uses cl100k_base encoding as approximation - actual count may vary by model.
    """
    tokenizer = get_tokenizer()
    if tokenizer is None:
        return 0
    try:
        return len(tokenizer.encode(text))
    except Exception:
        return 0


def is_context_overflow_error(error: Exception) -> bool:
    """
    Check if an error is due to context window overflow (typically from LLM repetition loops).
    
    Returns True if the error indicates context size exceeded.
    """
    if isinstance(error, ModelHTTPError):
        # Check for 400 status code and context size error messages
        if error.status_code == 400:
            error_msg = str(error).lower()
            return any(phrase in error_msg for phrase in [
                'exceed_context_size',
                'context size',
                'context length',
                'too many tokens',
                'maximum context'
            ])
    return False


# Pydantic models for structured outputs

class CharacterInfo(BaseModel):
    """Information about a single character with explicit operation type."""
    reason: str = Field(description="Brief explanation: 1) What mentions/clues found, 2) Operation type justification, 3) Key distinguishing details")
    operation: Literal["insert", "update", "merge"] = Field(description="Operation type: MUST be exactly 'insert' (brand new character), 'update' (same name, add info), or 'merge' (consolidate old_name into new canonical name)")
    name: str = Field(description="Canonical character name (lowercase) - use most complete form available")
    existing_name: Optional[str] = Field(default=None, description="REQUIRED for 'merge' operations ONLY: the existing character name to consolidate (e.g., 'mr. dursley' when name is 'vernon dursley'). MUST be null for 'insert' and 'update'.")
    age: Literal["child", "adult", "elderly"] = Field(description="Age category: MUST be exactly 'child', 'adult', or 'elderly'")
    gender: Literal["male", "female", "unknown"] = Field(description="Gender: MUST be exactly 'male', 'female', or 'unknown'")
    description: str = Field(description="Brief 2-3 sentence description with distinguishing features")


class CharacterExtractionResult(BaseModel):
    """Result from character information extraction."""
    characters: List[CharacterInfo] = Field(
        default_factory=list,
        description="List of characters found or updated in the text"
    )


class SpeakerAttributionResult(BaseModel):
    """Result from dialogue speaker attribution."""
    reasoning: str = Field(description="Structured explanation of how the speaker was identified. Include: 1) Dialogue tag scan results, 2) Character matching process, 3) Final decision rationale")
    speaker: str = Field(description="Canonical character name who is speaking (lowercase)")
    is_new_character: bool = Field(description="Whether this is a newly identified character")
    character_info: Optional[CharacterInfo] = Field(
        default=None,
        description="Character information if this is a new character"
    )


def has_dialogue(line: str) -> bool:
    """Check if a line contains dialogue (text in quotes)."""
    return bool(re.search(r'"[^"]+"', line))


def preprocess_text_into_lines(text: str) -> List[Dict]:
    """
    Preprocess text by splitting lines with mixed dialogue/narrator content into separate lines.
    This simplifies downstream processing by making everything a simple sequence.
    
    Args:
        text: The full book text
        
    Returns:
        List of dicts with structure:
        {
            "type": "narrator" | "dialogue",
            "content": str,
            "original_line_idx": int,  # Which original line this came from
            "original_line": str        # The full original line (for context)
        }
    
    Example:
        Input line: 'He said, "Hello," and walked away.'
        Output: [
            {"type": "narrator", "content": "He said,", "original_line_idx": 5, "original_line": 'He said...'},
            {"type": "dialogue", "content": '"Hello,"', "original_line_idx": 5, "original_line": 'He said...'},
            {"type": "narrator", "content": "and walked away.", "original_line_idx": 5, "original_line": 'He said...'}
        ]
    """
    original_lines = text.split("\n")
    processed_items = []
    
    for line_idx, line in enumerate(original_lines):
        # Empty lines remain as narrator lines
        if not line.strip():
            processed_items.append({
                "type": "narrator",
                "content": line,
                "original_line_idx": line_idx,
                "original_line": line
            })
            continue
        
        # Check if line has dialogue
        if has_dialogue(line):
            # Split into parts
            last_end = 0
            
            for match in re.finditer(r'"[^"]+"', line):
                start, end = match.span()
                
                # Add narrator text before this dialogue (if any)
                if start > last_end:
                    narrator_text = line[last_end:start].strip()
                    if narrator_text:
                        processed_items.append({
                            "type": "narrator",
                            "content": narrator_text,
                            "original_line_idx": line_idx,
                            "original_line": line
                        })
                
                # Add the dialogue itself
                dialogue_text = match.group(0)
                processed_items.append({
                    "type": "dialogue",
                    "content": dialogue_text,
                    "original_line_idx": line_idx,
                    "original_line": line
                })
                
                last_end = end
            
            # Add any remaining narrator text after the last dialogue
            if last_end < len(line):
                narrator_text = line[last_end:].strip()
                if narrator_text:
                    processed_items.append({
                        "type": "narrator",
                        "content": narrator_text,
                        "original_line_idx": line_idx,
                        "original_line": line
                    })
        else:
            # Pure narrator line
            processed_items.append({
                "type": "narrator",
                "content": line,
                "original_line_idx": line_idx,
                "original_line": line
            })
    
    return processed_items


def calculate_gender_score(age: str, gender: str) -> int:
    """
    Calculate gender score based on age and gender.
    Returns a score from 1-10 where 1 is completely masculine and 10 is completely feminine.
    """
    gender_score = 5  # Default to neutral/unknown
    
    if gender == "male":
        if age == "child":
            gender_score = 4  # Slightly masculine for male children
        elif age == "adult":
            gender_score = random.choice([1, 2, 3])  # Mostly to completely masculine for male adults
        elif age == "elderly":
            gender_score = random.choice([1, 2])  # Mostly to completely masculine for elderly males
    elif gender == "female":
        if age == "child":
            gender_score = 10  # Completely feminine for female children
        elif age == "adult":
            gender_score = random.choice([7, 8, 9])  # Mostly to completely feminine for female adults
        elif age == "elderly":
            gender_score = random.choice([6, 7])  # Slightly to moderately feminine for elderly females
    
    return gender_score


def get_context_for_item(
    processed_items: List[Dict],
    current_idx: int,
    line_map: List[Dict],
    max_tokens: int = MAX_CONTEXT_TOKENS_PER_DIRECTION,
    items_limit: int = MAX_CONTEXT_LINES * 3  # More items since lines are split
) -> Tuple[str, str]:
    """
    Get context window around a dialogue item with speaker annotations.
    Works with preprocessed items from preprocess_text_into_lines().
    
    Args:
        processed_items: List of preprocessed items
        current_idx: Index of current dialogue item
        line_map: Already processed items with speaker attributions
        max_tokens: Maximum tokens for context in each direction
        items_limit: Maximum number of items to include
    
    Returns:
        Tuple of (context_before_text, context_after_text) as formatted strings
    """
    context_before_parts = []
    context_after_parts = []
    
    # Get context before (working backwards)
    token_count = 0
    for i in range(current_idx - 1, max(0, current_idx - items_limit) - 1, -1):
        if i < 0:
            break
        
        item = processed_items[i]
        content = item["content"]
        
        # Format with speaker info if already processed
        if i < len(line_map):
            speaker = line_map[i].get("speaker", "narrator")
            if speaker != "narrator" and item["type"] == "dialogue":
                formatted = f"[{speaker}]: {content}"
            else:
                formatted = content
        else:
            formatted = content
        
        # Count tokens
        line_tokens = count_tokens(formatted)
        if token_count + line_tokens > max_tokens:
            break
        
        context_before_parts.insert(0, formatted)
        token_count += line_tokens
    
    # Get context after (working forwards)
    token_count = 0
    for i in range(current_idx + 1, min(len(processed_items), current_idx + items_limit + 1)):
        if i >= len(processed_items):
            break
        
        item = processed_items[i]
        content = item["content"]
        
        # Count tokens
        line_tokens = count_tokens(content)
        if token_count + line_tokens > max_tokens:
            break
        
        context_after_parts.append(content)
        token_count += line_tokens
    
    context_before_text = "\n".join(context_before_parts) if context_before_parts else "[No previous context]"
    context_after_text = "\n".join(context_after_parts) if context_after_parts else "[No following context]"
    
    return context_before_text, context_after_text


def format_character_map_for_prompt(character_map: Dict[str, Dict]) -> str:
    """Format character map as a readable string for LLM prompts."""
    character_list = []
    for char_name, char_info in character_map.items():
        character_list.append(
            f"- {char_name}: {char_info.get('description', 'No description yet')} "
            f"(Age: {char_info.get('age', 'unknown')}, Gender: {char_info.get('gender', 'unknown')})"
        )
    return "\n".join(character_list) if character_list else "No characters identified yet."


async def extract_character_info_from_batch(
    batch_lines: List[str],
    character_map: Dict[str, Dict],
    async_openai_client,
    model_name: str
) -> Dict[str, Dict]:
    """
    Extract character information from a batch of non-dialogue lines using Pydantic AI.
    Returns updates to character_map (new characters or updated descriptions).
    """
    try:
        batch_text = "\n".join(batch_lines)
        no_think_token = check_if_have_to_include_no_think_token()
        
        # Format current character map for LLM
        character_context = format_character_map_for_prompt(character_map)
        
        # Create system prompt
        system_prompt = f"""{no_think_token}
You are an expert at analyzing narrative text and extracting character information. Your task is to identify any NEW characters introduced in the text or find NEW information about EXISTING characters.

IMPORTANT: ONLY extract PEOPLE and SPEAKING HUMANOID BEINGS.
DO NOT extract locations, objects, institutions, events, or animals - these are not characters who speak dialogue.

Current known characters:
{character_context}

CRITICAL INSTRUCTIONS FOR CHARACTER IDENTIFICATION:

1. **Check for Existing Characters FIRST** - Before adding a new character, carefully check if they might already exist under a different name:
   - Full names vs. surnames only (e.g., "Vernon Dursley" = "Mr. Dursley" = "Dursley")
   - Titles with names (e.g., "Professor McGonagall" = "McGonagall")
   - First names vs. full names (e.g., "Harry" = "Harry Potter")
   - Familial titles (e.g., "Uncle Vernon" = "Vernon Dursley")
   - Nicknames and informal references (e.g., "Hermione" = "Hermione Granger")
   - Descriptive references to known characters (e.g., "the old man" might be an already-known elderly character)
   
   **BEFORE creating ANY new character, you MUST:**
   - Check EVERY existing character name to see if current reference could match
   - Look for substring matches (e.g., "Dursley" matches "Vernon Dursley")
   - Look for name variations (e.g., "centaur" might match existing character described as centaur)
   - Check if title + surname matches full name (e.g., "Mr. Dursley" = "Vernon Dursley")
   - If >70% confident it's the same person, UPDATE the existing character instead
   - When in doubt, UPDATE rather than CREATE to avoid duplicates
   
2. **Operation Types** - You MUST specify EXACTLY one of these three operations for each character:
   CRITICAL: operation field accepts ONLY these exact strings: "insert", "update", "merge"
   Any other value (like "create", "add", "new") will cause validation failure and retry!
   
   **INSERT** - Brand new character not in known list:
   - Use when: Character appears for first time
   - Set: operation="insert", existing_name=null
   - Example: Found "Hagrid" and no similar character exists -> INSERT "hagrid"
   
   **UPDATE** - Same character, same name, new information:
   - Use when: Adding details to an existing character (same canonical name)
   - Set: operation="update", name=[existing name], existing_name=None
   - Example: "vernon dursley" exists, found more description -> UPDATE "vernon dursley"
   
   **MERGE** - Different names, same person (consolidate to most complete name):
   - Use when: Found a more complete/better name for an existing character
   - Set: operation="merge", name=[NEW canonical name], existing_name=[OLD name to merge from]
   - Example: Have "mr. dursley", found "Vernon Dursley" -> MERGE existing_name="mr. dursley" into name="vernon dursley"
   - Example: Have "dumbledore", found "Albus Dumbledore" -> MERGE existing_name="dumbledore" into name="albus dumbledore"
   - CRITICAL: existing_name MUST be a VALID character name from the known list!
   - CRITICAL: name and existing_name MUST be DIFFERENT! If same name, use UPDATE instead!
   - WRONG: MERGE existing_name=None or existing_name="none" or existing_name="null" (use INSERT!)
   - WRONG: MERGE existing_name="aunt petunia" into name="aunt petunia" (use UPDATE!)
   - CORRECT: MERGE existing_name="mr. dursley" into name="vernon dursley" (different names, both valid)
   - CORRECT: UPDATE name="aunt petunia" (same name = UPDATE, not MERGE)
   - CORRECT: INSERT name="new character" (brand new = INSERT, not MERGE)
   
   **Name Priority for MERGE**:
   - Full name > Partial name ("vernon dursley" > "mr. dursley")
   - With first name > Title only ("harry potter" > "mr. potter")
   - Keep names lowercase for consistency

3. **Character Extraction Process**:
   - Actively look for character introductions, names, physical descriptions, age indicators, gender clues, and relationships
   - Extract from BOTH narrative text AND dialogue (e.g., '"I'm Hagrid" said the giant' -> extract "hagrid")
   - Self-introductions in dialogue are important (e.g., '"My name is..."', '"Call me..."', '"I am..."')
   - For NEW characters: extract name (most complete form available), brief description (2-3 sentences max)
   - For EXISTING characters: only update if you find significant NEW information or a more complete name form
   - **Be proactive**: If someone has a name and any context about them, extract them as a character
   - Names with descriptions are ALWAYS characters (e.g., "Mr. Dursley was the director of a firm" -> extract "mr. dursley")
   - Dialogue tags with names are ALWAYS characters (e.g., '"Hello," said Mr. Ollivander' -> extract "mr. ollivander")
   
   **CRITICAL FIELD VALIDATION**:
   - age: MUST be EXACTLY "child", "adult", or "elderly" (no other values accepted!)
   - gender: MUST be EXACTLY "male", "female", or "unknown" (no other values accepted!)
   - If unsure, use: age="adult", gender="unknown"
   
4. **Description Quality**:
   - Keep descriptions brief but distinctive
   - Include relationships to other characters (e.g., "Harry's uncle", "Hermione's friend")
   - Include physical traits, personality, or role if mentioned
   - These descriptions help identify the same character referenced differently later

5. **Output Requirements & Reasoning Format**:
   - Return ALL characters that appear or are referenced in this text batch with their names
   - ONLY return empty list if the text is truly pure description/setting with no named individuals
   - **When in doubt, extract the character** - it's better to extract than to miss
   
   **CRITICAL - Reasoning Structure (think through this FIRST before filling other fields):**
   For each character, your 'reason' field MUST follow this format:
   ```
   1. FOUND: [What name/reference did you find in text?]
   2. CHECK: [Does this match any existing character? Which one?]
   3. OPERATION: [INSERT (new) / UPDATE (same name, new info) / MERGE (old_name -> new_name)]
   ```
   
   Examples:
   - INSERT: "1. FOUND: 'Hagrid' with description. 2. CHECK: No existing Hagrid found. 3. OPERATION: INSERT 'hagrid'"
   - UPDATE: "1. FOUND: More details about Vernon Dursley. 2. CHECK: Matches existing 'vernon dursley'. 3. OPERATION: UPDATE 'vernon dursley'"
   - MERGE: "1. FOUND: 'Vernon Dursley' is full name. 2. CHECK: Matches existing 'mr. dursley'. 3. OPERATION: MERGE 'mr. dursley' -> 'vernon dursley'"

6. **What Qualifies as a Character**:
   **EXTRACT these as characters:**
   - Human beings with proper names (e.g., "Harry", "Mr. Dursley", "Professor McGonagall")
   - Humanoid beings with names who can speak (e.g., ghosts, centaurs, named goblins)
   - Named individuals with descriptions (e.g., "Mr. Dursley was the director...")
   - Family members mentioned by name or title (e.g., "Mrs. Dursley", "their son Dudley")
   
   **DO NOT EXTRACT these (they are NOT speaking characters):**
   - LOCATIONS: places, buildings, rooms, streets, stations (e.g., "Diagon Alley", "King's Cross Station", "Great Hall", "Leaky Cauldron", "Privet Drive", "library", "kitchens", "corridors", "Platform 9 3/4")
   - OBJECTS: items, tools, clothing, furniture, vehicles (e.g., "Hogwarts Express", "Mirror of Erised", "Philosopher's Stone", "Invisibility Cloak", "Daily Prophet", "put-outer")
   - INSTITUTIONS: organizations, banks, governments, schools (e.g., "Gringotts", "Ministry of Magic")
   - EVENTS/ACTIVITIES: games, fights, meals, ceremonies (e.g., "chess game", "snowball fight", "Christmas dinner")
   - ANIMALS/PETS: non-speaking creatures (e.g., "Hedwig", "Fang", "Norbert", "Mrs. Norris", "Scabbers")
   
   **Test: "Would this need a voice actor to speak dialogue?" If NO, do not extract it.**

OPERATION EXAMPLES (follow these patterns):

**INSERT Examples**:
- Text: "Mr. Dursley was the director..." + no Dursley exists -> INSERT operation="insert", name="mr. dursley"
- Text: "Professor Dumbledore arrived" + no Dumbledore exists -> INSERT operation="insert", name="professor dumbledore"
- Text: "Hagrid stepped through the door" + no Hagrid exists -> INSERT operation="insert", name="hagrid"

**UPDATE Examples**:
- Have "vernon dursley", text adds more description -> UPDATE operation="update", name="vernon dursley"
- Have "harry potter", text mentions his age/appearance -> UPDATE operation="update", name="harry potter"

**MERGE Examples** (most important for accuracy):
- Have "mr. dursley", found "Vernon Dursley" -> MERGE operation="merge", name="vernon dursley", existing_name="mr. dursley"
- Have "dumbledore", found "Albus Dumbledore" -> MERGE operation="merge", name="albus dumbledore", existing_name="dumbledore"
- Have "professor mcgonagall", found "Minerva McGonagall" -> MERGE operation="merge", name="minerva mcgonagall", existing_name="professor mcgonagall"
- Have "uncle vernon", found "Vernon Dursley" -> MERGE operation="merge", name="vernon dursley", existing_name="uncle vernon"

**DON'T Extract**:
- Generic references without names: "the boy", "a man", "someone" (no proper name given)
- Locations, objects, institutions, events, or animals (see section 6 above for detailed examples)

ANTI-DUPLICATE EXAMPLES (use MERGE for these):
- "Malfoy" when "Draco Malfoy" exists -> MERGE operation="merge", name="draco malfoy", existing_name="malfoy" (if "malfoy" was extracted earlier)
- "Dumbledore" when "Albus Dumbledore" exists -> MERGE operation="merge", name="albus dumbledore", existing_name="dumbledore"
- "Neville" when "Neville Longbottom" exists -> MERGE operation="merge", name="neville longbottom", existing_name="neville"
- Don't create generic references: "the twins", "a centaur", "the boy" (no proper names)

REQUIRED JSON KEYS for each character:
- "name": (string)
- "age": ("child", "adult", or "elderly")
- "gender": ("male", "female", or "unknown")
- "description": (detailed physical/personality description)
- "existing_name": (string or null)
- "operation": ("insert", "update", or "merge")
- "reason": (STRICTLY MAX 10 WORDS. e.g., "New character found, no match in list.")

IMPORTANT: Keep "description" and "reason" fields very concise to avoid cutting off the JSON.

IMPORTANT: Output ONLY the raw JSON. Do NOT use <tool_call> tags. Start your response with {{ and end with }}."""
        
        # Create user prompt
        user_prompt = f"""Analyze this text excerpt and extract character information:

<text_excerpt>
{batch_text}
</text_excerpt>"""
        
        # Count tokens for monitoring
        system_tokens = count_tokens(system_prompt)
        user_tokens = count_tokens(user_prompt)
        total_input_tokens = system_tokens + user_tokens

        # Manual retry logic with escalating penalties for context overflow (LLM repetition loops)
        max_retries = 3
        result = None
        
        for attempt in range(max_retries):
            try:
                # Calculate escalating penalties for this attempt
                current_presence = PRESENCE_PENALTY + (attempt * 0.2)  # +0.2 per retry
                current_frequency = FREQUENCY_PENALTY + (attempt * 0.2)  # +0.2 per retry
                current_repeat = REPEAT_PENALTY + (attempt * 0.05)  # +0.05 per retry
                
                if attempt > 0:
                    print(f"🔄 Character Extraction - Retry attempt {attempt + 1}/{max_retries}")
                    print(f"   Increasing penalties: presence={current_presence:.2f}, frequency={current_frequency:.2f}, repeat={current_repeat:.2f}")
                
                # Create Pydantic AI agent without structured output
                provider = OpenAIProvider(openai_client=async_openai_client)
                model = OpenAIChatModel(model_name, provider=provider)
                agent = Agent(
                    #model=model,
                    model=LoggingModel(model),
                    #output_type=CharacterExtractionResult,
                    retries=3, 
                    # result_tool_choice='none',
                      # Auto-retry on validation failures (e.g., invalid enum values)
                    # Pydantic AI will automatically retry if LLM outputs:
                    # - Invalid operation (not "insert"/"update"/"merge")
                    # - Invalid age (not "child"/"adult"/"elderly")
                    # - Invalid gender (not "male"/"female"/"unknown")
                    # It sends the validation error back to LLM to fix!
                    model_settings={
                        "temperature": TEMPERATURE,
                        "presence_penalty": current_presence,
                        "frequency_penalty": current_frequency,
                        "repeat_penalty": current_repeat,
                        "max_tokens": 2048,
                    },
                    system_prompt=system_prompt
                )
                
                # Run agent to get structured output
                log_prompts(system_prompt, user_prompt, "Pass 1: Character Extraction")
                result = await agent.run(user_prompt)

                # result.data is now a string because we removed output_type
                raw_text = result.output

                try:
                    # 1. Extract JSON from potential text filler
                    json_match = re.search(r'(\{.*\})', raw_text, re.DOTALL)
                    if not json_match:
                        raise ValueError("No JSON block found in response")
                    
                    json_data = json.loads(json_match.group(1))
                    
                    # 2. Manually validate against our Pydantic model
                    # This will raise an error if fields like 'description' are missing
                    validated_result = CharacterExtractionResult.model_validate(json_data)
                    updates = validated_result.characters
                    
                except Exception as e:
                    print(f"Extraction Error: {e}")
                    # Log the failure so we can see why it didn't validate
                    with open("llm_prompt_debug.log", "a", encoding="utf-8") as f:
                        f.write(f"\nVALIDATION FAILED: {str(e)}\n")
                    # Return empty to allow the loop to continue or retry
                    updates = []                


                token_usage = result.usage()
                # print("--------------------------------")
                # output_dict = json.loads(result.output.model_dump_json())
                # print(json.dumps({
                #     "batch_text": batch_text,
                #     **output_dict
                # }, indent=4))
                print(f"📊 Character Extraction - Usage: {token_usage.input_tokens} input, {token_usage.output_tokens} output, {token_usage.total_tokens} total")
                
                # Success! Break out of retry loop
                break
                
            except Exception as e:
                if is_context_overflow_error(e):
                    if attempt < max_retries - 1:
                        print(f"⚠️  Context overflow detected (likely LLM repetition loop). Retrying with higher penalties...")
                        continue
                    else:
                        print(f"❌ Context overflow persisted after {max_retries} retries. Giving up.")
                        raise
                else:
                    # Different error, don't retry
                    raise
        
        if result is None:
            raise Exception("Failed to get result after retries")
        
        # We use the 'updates' list created in our manual parsing block above
        final_updates = {}
        merges = {}  # Track merge operations: old_name → new_name

        for char in updates: # 'updates' is the list of CharacterInfo objects from manual parsing
            char_name = char.name.strip().lower()
            if not char_name:
                continue
            
            operation = char.operation  
            age = char.age  
            gender = char.gender  
            
            if operation == "insert":
                print(f"✨ INSERT: New character '{char_name}'")
                final_updates[char_name] = {
                    "name": char_name,
                    "age": age,
                    "gender": gender,
                    "gender_score": calculate_gender_score(age, gender),
                    "description": char.description
                }
                
            elif operation == "update":
                print(f"🔄 UPDATE: Updating '{char_name}'")
                if char_name in character_map:
                    existing = character_map[char_name]
                    if existing.get("age") != "unknown":
                        age = existing.get("age", age)
                    if existing.get("gender") != "unknown":
                        gender = existing.get("gender", gender)
                    existing_desc = existing.get("description", "")
                    description = char.description if len(char.description) > len(existing_desc) else existing_desc
                else:
                    description = char.description
                    
                final_updates[char_name] = {
                    "name": char_name,
                    "age": age,
                    "gender": gender,
                    "gender_score": calculate_gender_score(age, gender),
                    "description": description
                }
                
            elif operation == "merge":
                old_name = char.existing_name.strip().lower() if char.existing_name else None
                
                if not old_name or old_name in ["none", "null", "unknown"]:
                    continue 
                
                if old_name == char_name:
                    # Logic for treating merge as update...
                    pass 
                elif old_name in character_map:
                    print(f"🔀 MERGE: '{old_name}' → '{char_name}'")
                    merges[old_name] = char_name
                    # ... (rest of merge logic)
                
                final_updates[char_name] = {
                    "name": char_name,
                    "age": age,
                    "gender": gender,
                    "gender_score": calculate_gender_score(age, gender),
                    "description": char.description
                }
        
        # Finally, clean up the merges
        for old_name in merges.keys():
            if old_name in final_updates:
                del final_updates[old_name]
        
        return final_updates, merges    

    
    except Exception as e:
        print(f"Error extracting character info: {e}")
        print(f"\n{'='*80}")
        print(f"SYSTEM PROMPT:")
        print(f"{'='*80}")
        print(system_prompt)
        print(f"\n{'='*80}")
        print(f"USER PROMPT:")
        print(f"{'='*80}")
        print(user_prompt)
        print(f"{'='*80}\n")
        traceback.print_exc()
        return {}


async def identify_speaker_for_dialogue_matching_only(
    dialogue_text: str,
    context_before: str,
    context_after: str,
    last_speaker: str, # Added state parameter
    character_map: Dict[str, Dict],
    async_openai_client,
    model_name: str
) -> Dict[str, str]:
    character_names = list(character_map.keys())
    
    system_prompt = f"""
    You are an expert at dialogue attribution and emotional analysis.
    
    KNOWN CHARACTERS: {", ".join(character_names)}
    
    PREVIOUS STATE:
    The last known speaker was: "{last_speaker}"
    
    GOAL: Use the provided context and the previous speaker state to identify who is speaking the target dialogue. 
    In two-person dialogues, speakers usually alternate. If the previous speaker was the narrator, look for character names mentioned in the "Before" context.
    
    ALLOWED EMOTION TAGS:
    <laugh>, <chuckle>, <sigh>, <cough>, <sniffle>, <groan>, <yawn>, <gasp>
    
    REQUIRED OUTPUT FORMAT:
    Return ONLY a JSON object:
    {{"speaker": "name", "emotion": "<tag>" or null}}
    """

    user_prompt = f"""
    CONTEXT BEFORE:
    {context_before}

    TARGET DIALOGUE: 
    "{dialogue_text}"

    CONTEXT AFTER:
    {context_after}
    """
    try:
        provider = OpenAIProvider(openai_client=async_openai_client)
        model = OpenAIChatModel(model_name, provider=provider)
        agent = Agent(model=LoggingModel(model), retries=3, system_prompt=system_prompt)
        
        result = await agent.run(user_prompt)
        raw_text = result.output

        json_match = re.search(r'(\{.*\})', raw_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(1))
            return {
                "speaker": data.get("speaker", "unknown").lower().strip(),
                "emotion": data.get("emotion") if data.get("emotion") in ["<laugh>", "<chuckle>", "<sigh>", "<cough>", "<sniffle>", "<groan>", "<yawn>", "<gasp>"] else None
            }
    except Exception:
        pass
    return {"speaker": "unknown", "emotion": None}


async def llm_identify_characters_and_output_to_jsonl(
    text: str, 
    async_openai_client, 
    model_name: str, 
) -> Tuple[List[Dict], Set[str], Dict[str, Dict]]:
    """
    TWO-PASS APPROACH: Extract all characters first, then attribute dialogue.
    
    Pass 1: Extract ALL characters from entire text (including dialogue)
    Pass 2: Attribute speakers to dialogue (pure matching, no character creation)
    
    Args:
        text: The full book text
        async_openai_client: OpenAI client for LLM calls
        model_name: Name of the LLM model to use
    
    Returns:
        Tuple of (line_map, found_characters_set, character_map)
        - line_map: List of dicts with {"speaker": str, "line": str}
        - found_characters_set: Set of all character names found
        - character_map: Dict mapping character names to their demographic info
    """
    print("\n🚀 Starting TWO-PASS character identification...")
    
    # Preprocess text into simple sequence of items
    print("📝 Preprocessing text (splitting mixed lines)...")
    processed_items = preprocess_text_into_lines(text)
    total_items = len(processed_items)
    print(f"✅ Preprocessed into {total_items} items")
    
    # ==================== PASS 1: Extract ALL characters ====================
    print(f"\n{'='*80}")
    print("🔍 PASS 1: Extracting characters from ENTIRE text (narrator + dialogue)")
    print(f"{'='*80}")
    
    character_map = None
    async for update in extract_all_characters_from_full_text(
        processed_items,
        async_openai_client,
        model_name,
    ):
        yield update
        character_map = update
    
    print(f"\n✅ PASS 1 Complete!")
    print(f"📊 Extracted {len(character_map) - 1} characters (excluding narrator)")
    
    # Save intermediate character_gender_map after Pass 1
    print("💾 Saving character_gender_map.json after Pass 1...")
    character_gender_map_pass1 = {
        "legend": {
            "1": "completely masculine",
            "2": "mostly masculine",
            "3": "moderately masculine",
            "4": "slightly masculine",
            "5": "neutral/unknown",
            "6": "slightly feminine",
            "7": "moderately feminine",
            "8": "mostly feminine",
            "9": "almost completely feminine",
            "10": "completely feminine"
        },
        "scores": character_map
    }
    write_json_to_file(character_gender_map_pass1, "character_gender_map.json")
    print("✅ Character map saved after Pass 1")
    
    # ==================== PASS 2: Attribute speakers ====================
    print(f"\n{'='*80}")
    print("🎯 PASS 2: Attributing speakers to dialogue")
    print(f"{'='*80}")
    
    line_map = None
    async for update in attribute_speakers_to_dialogue(
        processed_items,
        character_map,
        async_openai_client,
        model_name
    ):
        yield update
        line_map = update
    
    print(f"\n✅ PASS 2 Complete!")
    print(f"📝 Attributed {sum(1 for item in line_map if item['speaker'] != 'narrator')} dialogue lines")
    
    # Build found_characters set (exclude special characters)
    found_characters = set(character_map.keys())
    found_characters.discard("narrator")
    found_characters.discard("unknown")
    
    # ==================== VALIDATION: Check for mismatches ====================
    print(f"\n{'='*80}")
    print("🔍 VALIDATION: Checking for speaker mismatches...")
    print(f"{'='*80}")
    
    # Extract all unique speakers from line_map
    speakers_in_output = set(item['speaker'] for item in line_map)
    speakers_in_character_map = set(character_map.keys())
    
    # Find speakers in output but not in character map
    invalid_speakers = speakers_in_output - speakers_in_character_map
    
    if invalid_speakers:
        print(f"❌ MISMATCH DETECTED!")
        print(f"   Speakers in output NOT in character map: {sorted(invalid_speakers)}")
        print(f"   Count: {len(invalid_speakers)}")
        
        # Show sample occurrences
        print(f"\n   Sample occurrences:")
        for speaker in sorted(invalid_speakers)[:5]:  # Show first 5
            sample_lines = [item['line'][:60] + "..." if len(item['line']) > 60 else item['line'] 
                          for item in line_map if item['speaker'] == speaker][:2]
            print(f"   - '{speaker}':")
            for line in sample_lines:
                print(f"     • {line}")
    else:
        print(f"✅ NO MISMATCHES FOUND!")
        print(f"   All speakers in output exist in character map.")

    # Write the processed lines to a JSONL file
    write_jsons_to_jsonl_file(line_map, "speaker_attributed_book.jsonl")
    
    print(f"\n📊 Statistics:")
    print(f"   - Speakers in character map: {len(speakers_in_character_map)}")
    print(f"   - Unique speakers in output: {len(speakers_in_output)}")
    print(f"   - Invalid speakers: {len(invalid_speakers)}")
    print(f"{'='*80}\n")
    
    print(f"\n{'='*80}")
    print(f"✅ TWO-PASS PROCESSING COMPLETE!")
    print(f"📊 Total characters: {len(found_characters)}")
    print(f"📝 Total items processed: {len(line_map)}")
    print(f"{'='*80}\n")
    
    yield line_map, found_characters, character_map


async def extract_all_characters_from_full_text(
    processed_items: List[Dict],
    async_openai_client,
    model_name: str,
) -> Dict[str, Dict]:
    """
    PASS 1: Extract all characters from the entire text (narrator + dialogue).
    Processes ALL text content to build a complete character database.
    
    Args:
        processed_items: List of preprocessed items from preprocess_text_into_lines()
        async_openai_client: OpenAI client
        model_name: Model name
    
    Returns:
        Complete character_map with all characters and their demographics
    """
    character_map: Dict[str, Dict] = {
        "narrator": {
            "name": "narrator",
            "age": "adult",
            "gender": "female",
            "gender_score": 0,
            "description": "The narrator of the story"
        },
        "unknown": {
            "name": "unknown",
            "age": "adult",
            "gender": "unknown",
            "gender_score": 5,
            "description": "Unknown or ambiguous speaker"
        }
    }
    
    batch: List[str] = []
    total_items = len(processed_items)
    
    for idx, item in enumerate(processed_items):
        progress_pct = int((idx + 1) * 100 / total_items)
        yield (f"Pass 1: Extracting Characters. Progress: {idx + 1}/{total_items} ({progress_pct}%)")
        print(f"Pass 1 Progress: {idx + 1}/{total_items} ({progress_pct}%)")
        
        content = item["content"]
        
        # Skip empty lines
        if not content.strip():
            continue

        # Add ALL content (both narrator and dialogue) to batch
        batch.append(content)
        
        # Process batch if it exceeds token limit
        batch_text = "\n".join(batch)
        current_batch_tokens = count_tokens(batch_text)
        
        if current_batch_tokens >= MAX_BATCH_TOKENS:
            updates, merges = await extract_character_info_from_batch(
                batch,
                character_map,
                async_openai_client,
                model_name
            )
            # Remove old names that were merged and track them
            for old_name, new_name in merges.items():
                if old_name in character_map:
                    del character_map[old_name]
            # Add/update characters
            character_map.update(updates)
            batch = []
    
    # Process any remaining batch
    if batch:
        updates, merges = await extract_character_info_from_batch(
            batch,
            character_map,
            async_openai_client,
            model_name
        )
        # Remove old names that were merged
        for old_name, new_name in merges.items():
            if old_name in character_map:
                del character_map[old_name]
        # Add/update characters
        character_map.update(updates)
    
    # Return character_map for downstream processing
    yield character_map



async def attribute_speakers_to_dialogue(processed_items, character_map, async_openai_client, model_name):
    attributed_items = []
    total_items = len(processed_items)
    dialogue_count = 0
    
    # INITIAL STATE: We assume the book starts with the narrator
    current_last_speaker = "narrator"

    yield "🎯 Starting Pass 2: Speaker & Emotion Attribution with State Tracking..."

    for i, item in enumerate(processed_items):
        if item["type"] == "dialogue":
            dialogue_count += 1
            
            # --- WINDOWED CONTEXT (5 lines) ---
            window_size = 5
            
            start_before = max(0, i - window_size)
            context_before = "\n".join([processed_items[j]["content"] for j in range(start_before, i)])
            
            end_after = min(total_items, i + 1 + window_size)
            context_after = "\n".join([processed_items[j]["content"] for j in range(i + 1, end_after)])

            # --- CALL LLM WITH STATE ---
            result_data = await identify_speaker_for_dialogue_matching_only(
                item["content"],
                context_before,
                context_after,
                current_last_speaker, # Pass the state
                character_map,
                async_openai_client,
                model_name
            )

            speaker = result_data.get("speaker", "unknown")
            emotion = result_data.get("emotion")

            # Update the state for the NEXT dialogue line
            current_last_speaker = speaker
            
            item["speaker"] = speaker
            if emotion and emotion != "null":
                item["content"] = f"{item['content']} {emotion}"
        else:
            # For prose, the "speaker" is narrator, 
            # but we DON'T necessarily update current_last_speaker to narrator
            # because we want to remember who was talking before the prose break.
            item["speaker"] = "narrator"

        attributed_items.append(item)

    yield f"✅ Pass 2 Complete! Attributed {dialogue_count} lines."
    yield attributed_items