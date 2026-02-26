import os


def read_schema(schema_path):
    '''
    Read the .schema file
    '''
    # TODO
    # Open the schema file and read its entire contents as a single string.
    # We do not parse or modify anything here; the caller will place this raw
    # text directly into the prompt so the model sees table/column names.
    with open(schema_path, "r") as f:
        text = f.read()
    # Return the raw schema text.
    return text

def extract_sql_query(response):
    '''
    Extract the SQL query from the model's response
    '''
    # TODO
    # We receive the model's raw text response (a single big string) and we want
    # to return exactly one SQL query as a plain string.
    #
    # Minimal steps:
    #   1) Remove obvious wrappers like "<eos>" and triple backticks.
    #   2) If "SQL:" exists, keep only the part after it.
    #   3) If fenced code blocks (``` ... ```) exist, keep only the inside.
    #   4) Find the first "SELECT" (case-insensitive) and keep from there.
    #   5) If a semicolon appears, cut at the first one (do not include it).
    #   6) Strip whitespace and return.
    #
    # We intentionally do not lowercase, reformat, or collapse spaces so we
    # preserve the model's casing/spacing as much as possible.
    text = response.replace("<eos>", "").replace("```", "").strip()

    # Keep text after a leading "SQL:" label if present.
    if "SQL:" in text:
        # print("!!!!!!!!!!!!!!text:\n", text)
        # print(text.split("SQL:", 1)[1])
        text = text.split("SQL:", 1)[1].replace("\n", " ")
        # print(text)

    # If there are still fenced code blocks, keep the content inside the first one.
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]

    # Start at the first "select" (case-insensitive). If not found, return empty.
    lower = text.lower()
    if "select" in lower:
        start = lower.index("select")
        text = text[start:]
    else:
        return ""

    # Stop at the first semicolon if present (do not include it).
    if ";" in text:
        text = text.split(";", 1)[0]

    # Final trim and return.
    return text.strip()

def save_logs(output_path, sql_em, record_em, record_f1, error_msgs):
    '''
    Save the logs of the experiment to files.
    You can change the format as needed.
    '''
    with open(output_path, "w") as f:
        f.write(f"SQL EM: {sql_em}\nRecord EM: {record_em}\nRecord F1: {record_f1}\nModel Error Messages: {error_msgs}\n")