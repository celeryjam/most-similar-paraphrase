import os
import re
import sympy as sp
from dataclasses import dataclass, asdict
from sympy.parsing.latex import parse_latex
from sympy import N
from fractions import Fraction
from collections import defaultdict, Counter
from typing import List
import math


@dataclass
class MathsRegEx:
    boxed_answer: str = r"(?:\\boxed{)([^}]+?)(?:})"
    qwen_markup: str = r"(?:\*\*)(.+?)(?:\*\*)"
    equation: str = r".*(?:=|equals|≈)\s*(.*?)(?=(?:\\(?![\(\[\$]))|\n|\.\s|\.(?=$)|$)"
    latex_style: str = r"(?<!\\)\$\$(.+?)(?<!\\)\$\$|(?<!\\)\$(.+?)(?<!\\)\$|\\[a-zA-Z]+(\{[^}]*\})*"
    # latex_inline_style1: str = r"(?:\$)([0-9+\-*/^=()., <>∞π√%]+)(?:\$)\s"
    # latex_inline_style2: str = r"\\\(([0-9+\-*/^=()., <>∞π√%]+)\\\)\s"
    # latex_display_style1: str = r"\$\$([0-9+\-*/^=()., <>∞π√%]+)\$\$\s"
    # latex_display_style2: str = r"\$\$([0-9+\-*/^=()., <>∞π√%]+)\$\$\s"
    complicated_number: str =  \
                            r"""
                                (?<!\w)                                       # Not preceded by a word character
                                (?:                                           # Full match (non-capturing)
                                    (?P<sign>-)?\s*?                           # Optional minus sign
                                    (?:\\*)?
                                    (?P<paren>\()?                             # Optional opening parenthesis
                                    (?P<inner_sign>-)?                         # Optional minus sign
                                    (?:\$|€|¥|£|AUD|USD|CAD|NZD)?\s*     # optional currency
                                    (?P<number>                                # Number core
                                    (?:\d{1,3}(?:(?:,\d{3})+|\.\d+|\d*))        # integer with or without thousands separators
                                    (?:\.\d+)?                           # optional decimal
                                    )
                                    (?P<rational>\s?/\s?(?:\$|€|¥|£|AUD|USD|CAD|NZD)?\s*?\d+)?                             # Optional rational part (e.g., /4)
                                    (?P<exp>[eE][+-]?\d+)?                     # Optional exponent
                                    (?:\s*[a-zA-ZµΩ°/²³]+(?:/[a-zA-Z]+)?)?     # Optional unit (kg, m/s, °C, etc.)
                                    (?P<paren_close>\))?                        # Optional closing parenthesis
                                    .*?(?P<percent>%)?                          # Optional percent
                                )
                                (?!\w)                                         # Not fol
                            """

    def to_dict(self):
        return asdict(self)
    
    def to_list(self) -> List[str]:
        return list(self.to_dict().values())

ANS_PATTERNS = MathsRegEx().to_dict()

def split_solution_into_steps(solution: str, delimeter="\n\n") -> List[str]:
    result = solution.split(delimeter)
    return result

def extract_answer_from_step(step: str, patterns) -> str:
    return normalize_answer(extract_answer_from_string(step, patterns))

def transform_text_sample(sample: str) -> List[str]:
    return split_solution_into_steps(sample)
    
def collect_heuristic_answer_at_each_step(samples: List[List[str]], patterns: defaultdict = None) -> defaultdict:
    '''
    Count heuristic answers at each step across samples and calculate conditional probabilities of next answer given the current answer
    '''
    next_answer = defaultdict(list)
    for sample in samples: 
        answers_for_this_sample = []
        for i in range(len(sample)-1):
            answer = extract_answer_from_string(sample[i], patterns)
            if answer is not None and answer!='':           
                if len(answers_for_this_sample)>0: 
                    next_answer[answers_for_this_sample[-1]].append(answer)
                answers_for_this_sample.append(answer)

    next_answer_count = {ans: Counter(next_ans) for ans, next_ans in next_answer.items()}

    next_ans_probs = defaultdict(defaultdict)
    for ans, next_ans_counter in next_answer_count.items():
        total_next_ans = sum(next_ans_counter.values())
        for next_ans, next_ans_count in next_ans_counter.items():
            next_ans_probs[ans][next_ans] = next_ans_count/total_next_ans
    return next_ans_probs

def remove_unbalanced_brackets(text):
    """
    Remove unmatched brackets anywhere in the string.
    Handles (), [], {}.
    """
    brackets = {'(': ')', '[': ']', '{': '}'}
    opening = set(brackets.keys())
    closing = set(brackets.values())
    stack = []
    result = []

    for ch in text:
        if ch in opening:
            stack.append((ch, len(result)))  # store index
            result.append(ch)
        elif ch in closing:
            if stack and brackets[stack[-1][0]] == ch:
                stack.pop()
                result.append(ch)
            # else skip unmatched closing
        else:
            result.append(ch)

    # Remove unmatched opening brackets
    # stack contains tuples (char, index)
    for _, idx in reversed(stack):
        result.pop(idx)

    return ''.join(result)

def clean_answer(answer):
    # 1. Keep content inside \text{…}, remove command itself
    answer = re.sub(r'\\text\{(.*?)\}', r'\1', answer)

    # 2. Remove markdown **
    answer = re.sub(r'\*\*', '', answer)

    # 3. Remove \left and \right
    answer = re.sub(r'\\left|\\right', '', answer)

    # 4. Remove angle symbols like ^\circ or \degree
    answer = re.sub(r'\^\\degree|\^\\circ', '', answer)

    # 5. Allowed LaTeX commands
    allowed_cmds = [
        'frac', 'sqrt', 'alpha', 'beta', 'gamma', 'delta', 'pi', 'theta',
        'lambda', 'mu', 'sigma', 'omega', 'le', 'ge', 'times', 'pm', 'neq',
        'infty', 'rightarrow', 'leftarrow', 'cdot', 'overline', 'underline',
        r'\{', r'\}', r'\(', r'\)', r'\[', r'\]'
    ]

    # Remove unsupported \commands
    answer = re.sub(
        r'\\(?!' + '|'.join(cmd.lstrip('\\') for cmd in allowed_cmds) + r')\S+',
        '',
        answer
    )

    # 6. Replace % with /100
    answer = re.sub(r'%', '/100', answer)

    # 7. Remove unwanted symbols but keep math, letters, and punctuation
    answer = re.sub(
        r'[^0-9a-zA-Z\.\,\:\;\+\-\*\/\^\_\=\<\>\(\)\[\]\{\}\\\\]',
        '',
        answer
    )

    # 8. Remove unbalanced brackets
    answer = remove_unbalanced_brackets(answer)

    # 9. Remove all whitespaces
    answer = re.sub(r'\s+', '', answer)

    # 10. Remove trailing backslashes or dots
    answer = re.sub(r"\\+$", "", answer)
    answer = answer.rstrip(".")

    return answer


def extract_answer_from_string(solution: str, patterns: dict=ANS_PATTERNS) -> str:
    """
        Extract the final answer from a math solution
        
        Args:
            solution: Generated solution text
            
        Returns:
            Extracted final answer
    """
    assert patterns is not None, "Answers recognition patterns have not been set!"
    matches = []
    for p_type, p in patterns.items():
        if p_type!="complicated_number":
            matches.extend(list(re.finditer(p, solution, flags=re.VERBOSE|re.DOTALL|re.MULTILINE)))

    if not matches:
        num_list = list(re.finditer(patterns["complicated_number"], solution, flags=re.VERBOSE|re.DOTALL|re.MULTILINE))
        if num_list:
            last_num = num_list[-1]
            matches.append(last_num)

    if matches:
        matches.sort(reverse=True, key=lambda match: match.start(1))
        ans = matches[0]
        ans = "".join([group for group in ans.groups() if group])
        clean_ans = clean_answer(ans)

        norm_ans = normalize_answer(clean_ans)

        if is_numeric(norm_ans):
            return norm_ans
        else:
            try:
                num_list = list(re.finditer(patterns["complicated_number"], norm_ans, flags=re.VERBOSE|re.DOTALL|re.MULTILINE))
                if num_list:
                    last_num = num_list[-1]
                ans = "".join([group for group in last_num.groups() if group])
                return normalize_answer(clean_answer(ans))
            except Exception as e:
                return norm_ans

def normalize_answer(answer: str) -> str:
        """
        Normalize mathematical answers for comparison
        
        Args:
            answer: Raw answer string
            
        Returns:
            Normalized answer string
        """
        if not answer:
            return ""
        # Remove extra whitespace
        answer = answer.strip()

        # Try to evaluate as a mathematical expression
        # try:          
            # Try to evaluate with sympy for Latex expression
        try:
            expr = parse_latex(answer)
            return str(float(N(expr)))
        except:
            return answer

def is_numeric(s):
    try:
        float(s)
        return True
    except:
        return False


def extract_gsm8k_correct_ans(text):
    ans_pattern = r'####\s(.*?)$'
    ans = re.findall(ans_pattern, text, flags=re.IGNORECASE|re.DOTALL)
    if ans:
        try:
            ans = ans[-1]
        except:
            ans = ''
    else:
        ans= ''
    return ans


def extract_gsm8k_ans(text):
    try:
        ans = extract_answer_from_string(text)
    except:
        ans = ''
    return ans

   
def extract_math500_correct_ans(text):
    ans = extract_math500_ans(text)
    return ans
    

def extract_math500_ans(text):
    """
    Extracts the final boxed answer from a math solution string,
    cleans it, parses LaTeX, and tries to evaluate numerically.

    Returns:
        sympy_expr (SymPy object or None)
        numeric_value (float or None) - only if evaluable
    """

    # 1. Extract the boxed answer if present
    ans_pattern = r'\\boxed{((?:[^{}]|{[^{}]*})+)}'
    matches = re.findall(ans_pattern, text, flags=re.DOTALL)
    if matches:
        raw_answer = matches[-1]  # take the last boxed answer
    else:
        raw_answer = text

    # 2. Clean up the LaTeX
    cleaned = remove_unbalanced_brackets(clean_answer(raw_answer))
    return cleaned




def normalize(x):
    if x is None:
        return None
    if isinstance(x, str):
        return x.strip().lower()
    return str(x)  # fallback for numbers, objects

def comb(n, k):
    if k > n:
        return 0
    return math.comb(n, k)
    
def pass_at_n(generated_answers, correct_answer, n_list = [1, 4, 16]):

    n_total = len(generated_answers)
    correct_norm = normalize(correct_answer)
    c = sum(normalize(ans) == correct_norm for ans in generated_answers if ans not in (None, ""))

    results = {}
    for k in n_list:
        if n_total == 0 or c == 0 or k > n_total:
            results[f"pass@{k}"] = 0.0
        else:
            results[f"pass@{k}"] = 1.0 - comb(n_total - c, k) / comb(n_total, k)

    return results

def majority_vote_at_n(generated_answers, correct_answer, n_list = [1, 4, 16], most_similar=True):
    """
    Compute majority vote@n (still a simple majority check).
    """
    correct_norm = normalize(correct_answer)

    results = {}
    for k in n_list:
        # Only consider top-k and normalize answers
        top_k = [normalize(ans) for ans in generated_answers[:k] 
                 if ans not in (None, "")]

        if not top_k:
            results[f"majority@{k}"] = 0
            continue

        most_common_answer, _ = Counter(top_k).most_common(1)[0]
        results[f"majority@{k}"] = int(most_common_answer == correct_norm)

    return results

def aggregate_metrics(dataset, n_list=[1, 4, 16]):
    pass_avg = {}
    maj_avg = {}
    n_examples = len(dataset)

    for k in n_list:
        pass_col = f"pass@{k}"
        maj_col = f"majority@{k}"

        # Sum the column and divide by number of examples to get average
        pass_avg[pass_col] = sum(dataset[pass_col]) / n_examples
        maj_avg[maj_col] = sum(dataset[maj_col]) / n_examples

    return pass_avg, maj_avg