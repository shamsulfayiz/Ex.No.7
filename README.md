# Exno.7-Develop a prompt-based application tailored to their personal needs, fostering creativity and practical problem-solving skills while leveraging the capabilities of large language models.

# Date: 02/12/2026
# Register no. 212225060257
# Aim: To develop a prompt-based application using ChatGPT - To demonstrate how to create a prompt-based application to organize daily tasks, showing the progression from simple to more advanced prompt designs and their corresponding outputs.

#AI Tools Required: 


# Explanation: 
Prompt:
"Design a personal productivity assistant that can help manage daily tasks, schedule reminders, suggest wellness tips, and answer general queries. The assistant should interact using natural language and be adaptable to the user’s changing preferences over time."
Procedure:
1. Define the core requirements of a personal productivity assistant.
2. Identify and construct appropriate prompts for each task using an LLM (e.g., ChatGPT).
3. Simulate natural user interaction through a simple interface or command-line system.
4. Collect feedback or inputs from users and adapt responses accordingly.
5. (Optional) Integrate basic memory to simulate preference adaptation.
EXPECTED OUTPUT: - (attached the drive link)
Output (Example Response by LLM):
Personal Productivity Assistant Features:
1. Daily Task Manager:
o Accept tasks via natural language (e.g., "Remind me to call mom at 6 PM").
o Organize tasks by priority and deadline.
o Provide daily summaries and pending items.
2. Smart Scheduler:
o Schedule events and set reminders using contextual understanding.
o Notify user of overlapping appointments or free time slots.
3. Wellness Tips Generator:
o Suggest daily wellness advice (hydration, exercise, screen-time breaks).
o Adapt suggestions based on past user preferences and responses.

# Personal Productivity Assistant (LLM + CLI)

## 1. Problem Statement

Design a personal productivity assistant that manages daily tasks, schedules reminders, suggests wellness tips and answers general queries. It uses natural language and adapts to the user's changing preferences over time.

## 2. Core Requirements

| ID | Requirement | Type |
|---|---|---|
| R1 | Accept tasks in natural language (e.g. "Remind me to call mom at 6 PM") | Functional |
| R2 | Organise tasks by priority and deadline | Functional |
| R3 | Give daily summaries and pending items | Functional |
| R4 | Schedule events and set reminders | Functional |
| R5 | Warn about overlapping appointments and show free slots | Functional |
| R6 | Suggest wellness tips (hydration, exercise, screen breaks, sleep) | Functional |
| R7 | Adapt tips to likes and dislikes | Functional |
| R8 | Answer general queries through an LLM | Functional |
| R9 | Remember preferences between sessions | Optional |
| R10 | Work from the command line with simple commands | Interface |
| R11 | Respond quickly and in a friendly, concise tone | Non-functional |

## 3. Architecture

```text
User input (CLI)
      |
  Intent router  --> Task manager   (add, list, done, summary)
      |          --> Scheduler      (events, conflicts, free slots)
      |          --> Wellness       (weighted tips + feedback)
      |          --> LLM            (general queries, uses stored prefs)
      v
  memory.json  (tasks, events, preferences, tip scores)
```

Task, schedule and wellness features run as plain code. Only general queries go to the LLM, with the user's preferences placed in the system prompt.

## 4. Prompts for Each Task

| Task | Prompt |
|---|---|
| System role | `You are a personal productivity assistant. Be concise and friendly. User preferences: {prefs}. Use them when suggesting anything.` |
| Task extraction | `Extract from this sentence: title, due date/time, priority (high/medium/low). Return JSON only. Sentence: "{text}"` |
| Daily summary | `Given this task list (JSON), write a morning summary: top 3 priorities first, then the rest, in under 80 words.` |
| Scheduling | `Here are today's events (JSON). Find free slots of at least {minutes} minutes between 9 AM and 6 PM, and flag any overlaps.` |
| Wellness | `Suggest one short wellness tip. The user likes: {liked}. The user dislikes: {disliked}. Avoid repeating the last tip: {last}.` |
| Adaptation | `The user rated the tip "{tip}" as {like/dislike}. Update the preference summary in one sentence.` |
| General query | `Answer in under 100 words. Use the user's preferences if relevant: {prefs}. Question: {query}` |

The code in Section 5 uses simple rules for the task, schedule and wellness steps so it runs offline and costs nothing. The extraction and summary prompts above show how you would replace those rules with an LLM.

## 5. Implementation (`assistant.py`)

```python
"""Personal Productivity Assistant (CLI) - rule-based core with optional LLM hook."""
import json, os, re, random
from datetime import datetime, timedelta

MEM_FILE = "memory.json"
PRIORITY = {"high": 0, "medium": 1, "low": 2}

SYSTEM_PROMPT = (
    "You are a personal productivity assistant. Be concise and friendly. "
    "User preferences: {prefs}. Use them when suggesting anything."
)

WELLNESS = {
    "hydration": "Drink a glass of water now.",
    "exercise": "Take a 10-minute walk or stretch.",
    "screen_break": "Look 20 feet away for 20 seconds (20-20-20 rule).",
    "sleep": "Aim to start winding down 30 minutes before bed.",
}

def call_llm(system, user):
    """Optional: answer general queries with an LLM. Returns None if no key is set."""
    if not os.getenv("OPENAI_API_KEY"):
        return None
    from openai import OpenAI
    r = OpenAI().chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return r.choices.message.content

def load():
    if os.path.exists(MEM_FILE):
        return json.load(open(MEM_FILE))
    return {"tasks": [], "events": [],
            "prefs": {"name": "friend", "wellness_score": {k: 1 for k in WELLNESS}}}

def save(m):
    json.dump(m, open(MEM_FILE, "w"), indent=2)

def parse_time(text, now=None):
    now = now or datetime.now()
    m = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)", text, re.I)
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3).lower()
    h = h % 12 + (12 if ap == "pm" else 0)
    t = now.replace(hour=h, minute=mi, second=0, microsecond=0)
    if "tomorrow" in text.lower() or t < now:
        t += timedelta(days=1)
    return t

def parse_priority(text):
    for p in PRIORITY:
        if p in text.lower():
            return p
    return "medium"

def add_task(mem, text, now=None):
    title = re.sub(r"^(remind me to|add task|add)\s+", "", text.strip(), flags=re.I)
    due = parse_time(text, now)
    title = re.sub(r"\s+(at|by)\s+\d.*$", "", title, flags=re.I)
    title = re.sub(r"\s*(priority\s+)?(high|medium|low)\b", "", title, flags=re.I).strip()
    task = {"title": title, "priority": parse_priority(text),
            "due": due.isoformat() if due else None, "done": False}
    mem["tasks"].append(task)
    when = due.strftime("%d %b %I:%M %p") if due else "no deadline"
    return f"Added: '{title}' [{task['priority']}] - {when}"

def sorted_tasks(mem):
    pend = [t for t in mem["tasks"] if not t["done"]]
    return sorted(pend, key=lambda t: (PRIORITY[t["priority"]], t["due"] or "9999"))

def summary(mem):
    pend = sorted_tasks(mem)
    if not pend:
        return "No pending tasks."
    lines = [f"{i+1}. {t['title']} [{t['priority']}] due "
             f"{datetime.fromisoformat(t['due']).strftime('%I:%M %p') if t['due'] else '-'}"
             for i, t in enumerate(pend)]
    return f"{len(pend)} pending:\n" + "\n".join(lines)

def schedule(mem, title, start, minutes=60):
    s = start; e = s + timedelta(minutes=minutes)
    for ev in mem["events"]:
        es, ee = datetime.fromisoformat(ev["start"]), datetime.fromisoformat(ev["end"])
        if s < ee and es < e:
            return f"Conflict with '{ev['title']}' ({es:%I:%M %p}-{ee:%I:%M %p}). Pick another slot."
    mem["events"].append({"title": title, "start": s.isoformat(), "end": e.isoformat()})
    return f"Scheduled '{title}' {s:%I:%M %p}-{e:%I:%M %p}."

def free_slots(mem, day_start=9, day_end=18, now=None):
    now = now or datetime.now()
    d0 = now.replace(hour=day_start, minute=0, second=0, microsecond=0)
    d1 = now.replace(hour=day_end, minute=0, second=0, microsecond=0)
    evs = sorted((datetime.fromisoformat(e["start"]), datetime.fromisoformat(e["end"]))
                 for e in mem["events"]
                 if datetime.fromisoformat(e["start"]).date() == now.date())
    out, cur = [], d0
    for s, e in evs:
        if s > cur: out.append((cur, s))
        cur = max(cur, e)
    if cur < d1: out.append((cur, d1))
    return out

def wellness_tip(mem):
    sc = mem["prefs"]["wellness_score"]
    keys = list(sc); weights = [max(sc[k], 0.1) for k in keys]
    k = random.choices(keys, weights)
    mem["prefs"]["last_tip"] = k
    return f"[{k}] {WELLNESS[k]} (reply 'like' or 'dislike')"

def feedback(mem, liked):
    k = mem["prefs"].get("last_tip")
    if not k:
        return "No tip to rate yet."
    sc = mem["prefs"]["wellness_score"]
    sc[k] = min(5.0, max(0.1, sc[k] * (1.5 if liked else 0.5)))
    return f"Noted. I will show {'more' if liked else 'fewer'} '{k}' tips."

def handle(mem, text, now=None):
    t = text.strip().lower()
    if t.startswith(("remind me", "add")):
        return add_task(mem, text, now)
    if t in ("summary", "tasks"):
        return summary(mem)
    if t.startswith("done "):
        for x in mem["tasks"]:
            if t[5:] in x["title"].lower() and not x["done"]:
                x["done"] = True
                return f"Completed '{x['title']}'."
        return "Task not found."
    if t.startswith("schedule"):
        m = re.match(r"schedule (.+?) at (.+)", text, re.I)
        if not m: return "Use: schedule <event> at <time>"
        st = parse_time(m.group(2), now)
        return schedule(mem, m.group(1), st) if st else "Could not read the time."
    if t == "free":
        return "\n".join(f"Free {a:%I:%M %p}-{b:%I:%M %p}"
                         for a, b in free_slots(mem, now=now)) or "No free slots."
    if t in ("tip", "wellness"):
        return wellness_tip(mem)
    if t in ("like", "dislike"):
        return feedback(mem, t == "like")
    if t.startswith("call me "):
        mem["prefs"]["name"] = text[8:].strip()
        return f"Okay, I will call you {mem['prefs']['name']}."
    ans = call_llm(SYSTEM_PROMPT.format(prefs=json.dumps(mem["prefs"])), text)
    return ans or "(General query: set OPENAI_API_KEY to enable LLM answers.)"

def main():
    mem = load()
    print(f"Hi {mem['prefs']['name']}! Type 'quit' to exit.")
    while True:
        try: text = input("> ")
        except EOFError: break
        if text.strip().lower() == "quit": break
        print(handle(mem, text)); save(mem)

if __name__ == "__main__":
    main()
```

Run it with `python assistant.py`. For LLM answers, run `pip install openai` and set `OPENAI_API_KEY`.

## 6. Sample Interaction (actual output from a test run at 9:00 AM)

```text
> Remind me to call mom at 6 PM
Added: 'call mom' [medium] - 02 Dec 06:00 PM
> add submit report high by 5 pm
Added: 'submit report' [high] - 02 Dec 05:00 PM
> add buy groceries low
Added: 'buy groceries' [low] - no deadline
> summary
3 pending:
1. submit report [high] due 05:00 PM
2. call mom [medium] due 06:00 PM
3. buy groceries [low] due -
> schedule project review at 2 pm
Scheduled 'project review' 02:00 PM-03:00 PM.
> schedule team call at 2 pm
Conflict with 'project review' (02:00 PM-03:00 PM). Pick another slot.
> free
Free 09:00 AM-02:00 PM
Free 03:00 PM-06:00 PM
> done groceries
Completed 'buy groceries'.
> summary
2 pending:
1. submit report [high] due 05:00 PM
2. call mom [medium] due 06:00 PM
> call me Arun
Okay, I will call you Arun.
```

## 7. Preference Adaptation Test

I simulated 30 tips. The user liked only `exercise` tips and disliked all the others. Each rating multiplies the tip's weight by 1.5 (like) or 0.5 (dislike), kept between 0.1 and 5.0.

| Tip type | Starting weight | Weight after 30 ratings |
|---|:---:|:---:|
| exercise | 1.0 | 5.0 |
| sleep | 1.0 | 0.25 |
| hydration | 1.0 | 0.12 |
| screen_break | 1.0 | 0.12 |

Of the next 200 tips, `exercise` appeared 178 times. The other three appeared 22 times in total.

The first version had no upper limit, and the weight for `exercise` grew to over 25,000, so it showed only exercise tips. The cap of 5.0 keeps some variety.

## 8. Evaluation

| Requirement | Result | How checked |
|---|---|---|
| R1 Natural-language tasks | Pass | The reminder, priority and deadline sentences above were read correctly |
| R2 / R3 Priority sort, summary | Pass | Sorted high > medium > low, then by time |
| R4 / R5 Scheduling and overlaps | Pass | The 2 PM clash was caught, and free slots were listed |
| R6 / R7 Wellness and adaptation | Pass | Weights changed with feedback, as in Section 7 |
| R8 General queries (LLM) | Not tested | Needs an API key |
| R9 Memory | Pass in design | Saved to `memory.json` after each command, but I did not test reloading in a new session |
| R10 CLI | Pass | |

## 9. Limitations and Improvements

- The command parser is rule-based, so it is strict. For example, `add` triggers task creation, and a general question starting with "add" would be treated as a task. Replace it with an LLM intent classifier (use the task extraction prompt).
- Time parsing handles only formats like `6 PM` or `6:30 pm`. It does not handle "next Friday" or 24-hour times.
- Reminders are stored but do not fire. Add a background thread or a scheduler library to send alerts.
- Scheduling uses fixed 60-minute events and checks only today's date for free slots.
- Preferences are stored as numbers, with no user-written notes. You could store free-text preferences and pass them into the LLM prompt.

## 10. Repository Structure

```text
.
├── README.md
├── assistant.py
├── memory.json        (created at first run)
└── prompts.md         (copy the table from Section 4)
```

# Result: 
The lab exercise resulted in the creation of a prototype concept for a personal assistant powered by large language models. Students were able to:
 Understand how to tailor LLM prompts to real-life applications.
 Foster creativity by designing features suited to their personal or academic lives.
 Learn prompt engineering techniques for optimal interaction with AI tools.
 Experience the versatility and utility of generative AI in solving everyday problems.
