"""
=========================================================
Career Recommendation Engine
AI Resume Screening System
=========================================================

Given a predicted resume category and the skills detected in
the resume, produces a full career report: recommended roles,
missing skills, certifications, hiring companies, an estimated
salary band, learning platforms, and a roadmap.

Covers all 25 categories in the training dataset (the original
version only covered 4, so 21 out of 25 possible predictions
returned an empty report).

Author : Ashish Kumar Prusty
=========================================================
"""

from __future__ import annotations

import streamlit as st

# =========================================================
# ROLE DATABASE — one entry per training-dataset category
# =========================================================

ROLE_DATABASE: dict[str, dict] = {
    "Advocate": {
        "roles": ["Legal Associate", "Corporate Counsel", "Litigation Associate"],
        "skills": ["Legal Research", "Litigation", "Contract Drafting", "Corporate Law", "Legal Compliance"],
        "certifications": ["Certificate in Corporate Law", "Certified Legal Compliance Professional"],
        "companies": ["Khaitan & Co", "AZB & Partners", "Cyril Amarchand Mangaldas", "Trilegal"],
        "salary": "₹3 LPA – ₹15 LPA",
        "learning_platforms": ["Coursera", "upGrad", "Manupatra"],
        "roadmap": ["Legal Research", "Contract Drafting", "Corporate Law", "Litigation", "Legal Compliance"],
    },
    "Arts": {
        "roles": ["Content Writer", "Graphic Designer", "Creative Associate"],
        "skills": ["Content Writing", "Graphic Design", "Adobe Photoshop", "Adobe Illustrator"],
        "certifications": ["Adobe Certified Professional", "Content Marketing Certification"],
        "companies": ["Ogilvy", "WPP", "Dentsu", "Publicis"],
        "salary": "₹2.5 LPA – ₹10 LPA",
        "learning_platforms": ["Coursera", "Skillshare", "Udemy"],
        "roadmap": ["Writing Fundamentals", "Graphic Design Basics", "Adobe Suite", "Portfolio Building"],
    },
    "Automation Testing": {
        "roles": ["Automation Test Engineer", "SDET", "QA Automation Lead"],
        "skills": ["Automation Testing", "Selenium", "TestNG", "API Testing", "Git", "JIRA"],
        "certifications": ["ISTQB", "Certified Agile Tester"],
        "companies": ["TCS", "Infosys", "Cognizant", "Capgemini"],
        "salary": "₹4 LPA – ₹18 LPA",
        "learning_platforms": ["Udemy", "Test Automation University", "Coursera"],
        "roadmap": ["Manual Testing", "Selenium", "TestNG", "API Testing", "CI/CD Integration"],
    },
    "Blockchain": {
        "roles": ["Blockchain Developer", "Smart Contract Engineer", "Web3 Developer"],
        "skills": ["Solidity", "Ethereum", "Smart Contracts", "Web3", "Blockchain Development"],
        "certifications": ["Certified Blockchain Developer", "Ethereum Developer Certification"],
        "companies": ["Polygon", "ConsenSys", "Coinbase"],
        "salary": "₹6 LPA – ₹30 LPA",
        "learning_platforms": ["Coursera", "Udemy", "Alchemy University"],
        "roadmap": ["Blockchain Basics", "Solidity", "Smart Contracts", "Web3.js", "Security Auditing"],
    },
    "Business Analyst": {
        "roles": ["Business Analyst", "Product Analyst", "Requirements Analyst"],
        "skills": ["Business Analysis", "Requirement Gathering", "Stakeholder Management", "SQL", "Data Analysis", "Excel"],
        "certifications": ["CBAP", "PMI-PBA", "Agile Business Analysis Certification"],
        "companies": ["Deloitte", "EY", "Accenture", "TCS"],
        "salary": "₹5 LPA – ₹20 LPA",
        "learning_platforms": ["Coursera", "IIBA", "Udemy"],
        "roadmap": ["Requirement Gathering", "Process Modeling", "SQL", "Data Analysis", "Stakeholder Management"],
    },
    "Civil Engineer": {
        "roles": ["Civil Engineer", "Site Engineer", "Structural Engineer"],
        "skills": ["AutoCAD", "STAAD Pro", "Revit", "Structural Analysis", "Surveying", "Construction Management"],
        "certifications": ["AutoCAD Certification", "PMP", "LEED Green Associate"],
        "companies": ["L&T", "Shapoorji Pallonji", "Tata Projects", "DLF"],
        "salary": "₹3 LPA – ₹14 LPA",
        "learning_platforms": ["NPTEL", "Coursera", "Udemy"],
        "roadmap": ["AutoCAD", "Structural Analysis", "STAAD Pro", "Construction Management"],
    },
    "Data Science": {
        "roles": ["Data Scientist", "Machine Learning Engineer", "AI Engineer", "Research Engineer"],
        "skills": ["Python", "Machine Learning", "Deep Learning", "SQL", "Pandas", "NumPy", "Scikit-learn", "TensorFlow", "PyTorch"],
        "certifications": ["Google Professional ML Engineer", "Microsoft AI Engineer", "IBM Data Science", "Azure AI Engineer Associate"],
        "companies": ["Google", "Microsoft", "Amazon", "IBM", "TCS", "Infosys", "Accenture"],
        "salary": "₹6 LPA – ₹35 LPA",
        "learning_platforms": ["Coursera", "Kaggle Learn", "DataCamp", "Udemy"],
        "roadmap": ["Python", "Statistics", "SQL", "Machine Learning", "Deep Learning", "NLP", "MLOps"],
    },
    "Database": {
        "roles": ["Database Administrator", "Database Developer", "Data Engineer"],
        "skills": ["SQL", "Oracle", "MySQL", "PostgreSQL", "Database Design", "NoSQL", "PL/SQL"],
        "certifications": ["Oracle Certified Professional", "MongoDB Certified DBA"],
        "companies": ["Oracle", "IBM", "TCS", "Wipro"],
        "salary": "₹4 LPA – ₹18 LPA",
        "learning_platforms": ["Coursera", "Udemy", "Oracle University"],
        "roadmap": ["SQL Fundamentals", "Database Design", "Performance Tuning", "NoSQL", "Backup & Recovery"],
    },
    "DevOps Engineer": {
        "roles": ["DevOps Engineer", "Site Reliability Engineer", "Cloud Engineer"],
        "skills": ["Docker", "Kubernetes", "AWS", "Jenkins", "CI/CD", "Linux", "Terraform", "Shell Scripting"],
        "certifications": ["AWS Certified DevOps Engineer", "Certified Kubernetes Administrator", "Azure DevOps Engineer Expert"],
        "companies": ["Amazon", "Microsoft", "Google", "Cisco", "Infosys"],
        "salary": "₹6 LPA – ₹28 LPA",
        "learning_platforms": ["Coursera", "A Cloud Guru", "Udemy", "KodeKloud"],
        "roadmap": ["Linux", "Docker", "CI/CD", "Kubernetes", "Cloud Platforms", "Infrastructure as Code"],
    },
    "DotNet Developer": {
        "roles": [".NET Developer", "Backend Developer", "Full Stack .NET Developer"],
        "skills": ["C#", "ASP.NET", ".NET Core", "SQL", "Entity Framework", "MVC", "Git"],
        "certifications": ["Microsoft Certified: .NET Developer", "Azure Developer Associate"],
        "companies": ["Microsoft", "Cognizant", "TCS", "Infosys", "Capgemini"],
        "salary": "₹4 LPA – ₹18 LPA",
        "learning_platforms": ["Microsoft Learn", "Udemy", "Pluralsight"],
        "roadmap": ["C# Basics", "ASP.NET", "Entity Framework", "MVC", "Web APIs", "Azure Deployment"],
    },
    "ETL Developer": {
        "roles": ["ETL Developer", "Data Warehouse Developer", "Data Engineer"],
        "skills": ["ETL", "Informatica", "SQL", "Data Warehousing", "SSIS", "Oracle", "PL/SQL"],
        "certifications": ["Informatica Certified Developer", "Microsoft Data Engineer Associate"],
        "companies": ["TCS", "Infosys", "Wipro", "Cognizant", "IBM"],
        "salary": "₹4 LPA – ₹18 LPA",
        "learning_platforms": ["Udemy", "Coursera", "Informatica University"],
        "roadmap": ["SQL", "ETL Concepts", "Informatica/SSIS", "Data Warehousing", "Performance Tuning"],
    },
    "Electrical Engineering": {
        "roles": ["Electrical Engineer", "Control Systems Engineer", "Power Systems Engineer"],
        "skills": ["PLC", "SCADA", "MATLAB", "Circuit Design", "Power Systems", "Electrical Wiring"],
        "certifications": ["Certified Electrical Safety Professional", "PLC Programming Certification"],
        "companies": ["Siemens", "ABB", "L&T", "BHEL", "Tata Power"],
        "salary": "₹3 LPA – ₹14 LPA",
        "learning_platforms": ["NPTEL", "Coursera", "Udemy"],
        "roadmap": ["Circuit Design", "PLC Programming", "SCADA", "Power Systems", "Industrial Automation"],
    },
    "HR": {
        "roles": ["HR Executive", "Talent Acquisition Specialist", "HR Business Partner"],
        "skills": ["Recruitment", "Payroll Management", "Employee Onboarding", "HRIS", "Talent Acquisition"],
        "certifications": ["SHRM-CP", "HR Analytics Certification"],
        "companies": ["TCS", "Infosys", "Accenture", "Wipro", "HCL"],
        "salary": "₹3 LPA – ₹15 LPA",
        "learning_platforms": ["Coursera", "SHRM", "Udemy"],
        "roadmap": ["Recruitment Basics", "HRIS Tools", "Payroll", "Employee Relations", "HR Analytics"],
    },
    "Hadoop": {
        "roles": ["Big Data Developer", "Hadoop Developer", "Data Engineer"],
        "skills": ["Hadoop", "Apache Spark", "Hive", "HDFS", "SQL", "Python", "MapReduce"],
        "certifications": ["Cloudera Certified Data Engineer", "Databricks Certified Associate"],
        "companies": ["TCS", "Infosys", "IBM", "Wipro", "Accenture"],
        "salary": "₹5 LPA – ₹22 LPA",
        "learning_platforms": ["Coursera", "Udemy", "Cloudera"],
        "roadmap": ["Hadoop Ecosystem", "HDFS", "Hive", "Spark", "Data Pipeline Design"],
    },
    "Health and fitness": {
        "roles": ["Fitness Coach", "Wellness Consultant", "Personal Trainer"],
        "skills": ["Personal Training", "Nutrition Planning", "Physiotherapy"],
        "certifications": ["ACE Certified Personal Trainer", "Certified Nutrition Specialist"],
        "companies": ["Cult.fit", "Gold's Gym", "Anytime Fitness"],
        "salary": "₹2.5 LPA – ₹10 LPA",
        "learning_platforms": ["Coursera", "ACE Fitness", "Udemy"],
        "roadmap": ["Exercise Science", "Nutrition Basics", "Client Assessment", "Program Design"],
    },
    "Java Developer": {
        "roles": ["Java Developer", "Backend Developer", "Software Engineer"],
        "skills": ["Java", "Spring Boot", "Hibernate", "SQL", "Git", "Microservices", "REST API", "Maven"],
        "certifications": ["Oracle Certified Java Programmer", "Spring Professional Certification"],
        "companies": ["TCS", "Infosys", "Amazon", "Cognizant", "Wipro"],
        "salary": "₹4 LPA – ₹22 LPA",
        "learning_platforms": ["Udemy", "Coursera", "Baeldung"],
        "roadmap": ["Core Java", "OOP", "Spring Boot", "Databases", "REST APIs", "Microservices"],
    },
    "Mechanical Engineer": {
        "roles": ["Mechanical Design Engineer", "Manufacturing Engineer", "Product Design Engineer"],
        "skills": ["SolidWorks", "CATIA", "ANSYS", "AutoCAD", "GD&T", "Structural Analysis"],
        "certifications": ["Certified SolidWorks Professional", "Six Sigma Green Belt"],
        "companies": ["Tata Motors", "Mahindra", "L&T", "Bosch", "Bajaj Auto"],
        "salary": "₹3 LPA – ₹14 LPA",
        "learning_platforms": ["NPTEL", "Coursera", "Udemy"],
        "roadmap": ["CAD Tools", "GD&T", "Simulation (ANSYS)", "Manufacturing Processes", "Quality Control"],
    },
    "Network Security Engineer": {
        "roles": ["Network Security Engineer", "SOC Analyst", "Security Consultant"],
        "skills": ["Networking", "Firewall Configuration", "VPN", "Cybersecurity", "Penetration Testing", "Wireshark"],
        "certifications": ["CompTIA Security+", "Certified Ethical Hacker", "CCNA Security"],
        "companies": ["Cisco", "IBM", "Deloitte", "Wipro", "TCS"],
        "salary": "₹5 LPA – ₹25 LPA",
        "learning_platforms": ["TryHackMe", "Hack The Box", "Cybrary", "Coursera"],
        "roadmap": ["Networking Basics", "Firewalls & VPNs", "Threat Detection", "Penetration Testing", "Incident Response"],
    },
    "Operations Manager": {
        "roles": ["Operations Manager", "Process Manager", "Delivery Manager"],
        "skills": ["Process Improvement", "Vendor Management", "Project Management", "Six Sigma", "SLA Management", "Risk Management"],
        "certifications": ["Six Sigma Black Belt", "PMP", "Certified Operations Manager"],
        "companies": ["Accenture", "TCS", "Genpact", "Concentrix", "Wipro"],
        "salary": "₹6 LPA – ₹24 LPA",
        "learning_platforms": ["Coursera", "Udemy", "PMI"],
        "roadmap": ["Process Mapping", "Vendor Management", "SLA Design", "Risk Management", "Team Leadership"],
    },
    "PMO": {
        "roles": ["PMO Analyst", "Project Coordinator", "Program Manager"],
        "skills": ["Project Management", "PMP", "Stakeholder Management", "Risk Management", "Requirement Gathering"],
        "certifications": ["PMP", "PRINCE2", "CAPM"],
        "companies": ["Accenture", "TCS", "Capgemini", "IBM", "Infosys"],
        "salary": "₹5 LPA – ₹20 LPA",
        "learning_platforms": ["PMI", "Coursera", "Udemy"],
        "roadmap": ["Project Fundamentals", "Scheduling", "Risk Management", "Stakeholder Communication", "PMP Prep"],
    },
    "Python Developer": {
        "roles": ["Python Developer", "Backend Developer", "Automation Engineer"],
        "skills": ["Python", "Django", "Flask", "SQL", "Git", "REST API", "FastAPI"],
        "certifications": ["PCEP", "PCAP", "Microsoft Python Certification"],
        "companies": ["TCS", "Infosys", "Amazon", "Wipro", "Cognizant"],
        "salary": "₹4 LPA – ₹20 LPA",
        "learning_platforms": ["Coursera", "Udemy", "Real Python"],
        "roadmap": ["Python Fundamentals", "OOP", "Django/Flask", "Databases", "REST APIs", "Deployment"],
    },
    "SAP Developer": {
        "roles": ["SAP ABAP Developer", "SAP Consultant", "SAP Functional Analyst"],
        "skills": ["SAP ABAP", "SAP HANA", "SAP MM", "SAP FICO"],
        "certifications": ["SAP Certified Development Associate", "SAP HANA Certification"],
        "companies": ["SAP", "TCS", "Accenture", "Capgemini", "Infosys"],
        "salary": "₹5 LPA – ₹22 LPA",
        "learning_platforms": ["SAP Learning Hub", "Udemy", "Coursera"],
        "roadmap": ["ABAP Basics", "SAP Modules", "HANA", "Reports & Interfaces", "Debugging"],
    },
    "Sales": {
        "roles": ["Sales Executive", "Business Development Executive", "Account Manager"],
        "skills": ["Salesforce", "CRM", "Lead Generation", "Negotiation", "Client Relationship Management", "B2B Sales"],
        "certifications": ["Salesforce Certified Sales Professional", "HubSpot Sales Certification"],
        "companies": ["Reliance", "HDFC Bank", "ICICI Bank", "Amazon", "Byju's"],
        "salary": "₹3 LPA – ₹15 LPA",
        "learning_platforms": ["HubSpot Academy", "Coursera", "Udemy"],
        "roadmap": ["Sales Fundamentals", "CRM Tools", "Negotiation", "Lead Generation", "Account Management"],
    },
    "Testing": {
        "roles": ["QA Engineer", "Test Analyst", "Manual Test Engineer"],
        "skills": ["Manual Testing", "Automation Testing", "Selenium", "TestNG", "API Testing", "JIRA", "SQL"],
        "certifications": ["ISTQB Foundation", "Certified Software Tester"],
        "companies": ["TCS", "Infosys", "Cognizant", "Capgemini", "Wipro"],
        "salary": "₹3 LPA – ₹15 LPA",
        "learning_platforms": ["Udemy", "Coursera", "ISTQB"],
        "roadmap": ["Manual Testing", "Test Case Design", "SQL", "Selenium Basics", "API Testing"],
    },
    "Web Designing": {
        "roles": ["Web Designer", "Frontend Developer", "UI Developer"],
        "skills": ["HTML", "CSS", "JavaScript", "React", "Git", "REST API"],
        "certifications": ["Meta Front-End Developer", "Responsive Web Design Certification"],
        "companies": ["Zoho", "Adobe", "Freshworks", "Infosys"],
        "salary": "₹3 LPA – ₹16 LPA",
        "learning_platforms": ["freeCodeCamp", "Frontend Mentor", "Coursera"],
        "roadmap": ["HTML & CSS", "JavaScript", "Responsive Design", "React", "UI/UX Basics"],
    },
}


# =========================================================
# LOOKUPS
# =========================================================

def get_role_data(category: str) -> dict | None:
    return ROLE_DATABASE.get(category)


def recommend_roles(category: str) -> list[str]:
    role = get_role_data(category)
    return role["roles"] if role else []


def recommend_skills(category: str) -> list[str]:
    role = get_role_data(category)
    return role["skills"] if role else []


def recommend_certifications(category: str) -> list[str]:
    role = get_role_data(category)
    return role["certifications"] if role else []


def recommend_companies(category: str) -> list[str]:
    role = get_role_data(category)
    return role["companies"] if role else []


def estimate_salary(category: str) -> str:
    role = get_role_data(category)
    return role["salary"] if role else "Salary information not available."


def learning_platforms(category: str) -> list[str]:
    role = get_role_data(category)
    return role["learning_platforms"] if role else []


def career_roadmap(category: str) -> list[str]:
    role = get_role_data(category)
    return role["roadmap"] if role else []


# =========================================================
# ANALYSIS
# =========================================================

def missing_skills_for_category(detected_skills: list[str], category: str) -> list[str]:
    """Expected-for-this-career skills not found in the resume."""

    expected = recommend_skills(category)
    detected_lower = {skill.lower() for skill in detected_skills}

    return [skill for skill in expected if skill.lower() not in detected_lower]


def skill_completion_score(detected_skills: list[str], category: str) -> float:
    """Percentage of this career's expected skills present in the resume."""

    expected = recommend_skills(category)

    if not expected:
        return 0.0

    detected_lower = {skill.lower() for skill in detected_skills}
    found = sum(1 for skill in expected if skill.lower() in detected_lower)

    return round(found / len(expected) * 100, 2)


def career_report(category: str, detected_skills: list[str]) -> dict:
    """The complete career recommendation report for one category."""

    return {
        "Recommended Roles": recommend_roles(category),
        "Recommended Skills": recommend_skills(category),
        "Missing Skills": missing_skills_for_category(detected_skills, category),
        "Skill Completion": skill_completion_score(detected_skills, category),
        "Certifications": recommend_certifications(category),
        "Companies": recommend_companies(category),
        "Salary": estimate_salary(category),
        "Learning Platforms": learning_platforms(category),
        "Roadmap": career_roadmap(category),
    }


def career_readiness(score: float) -> tuple[str, str]:
    """A qualitative readiness level from the skill-completion score."""

    if score >= 90:
        return "Excellent", "Ready for interviews."
    if score >= 80:
        return "Very Good", "Minor improvements recommended."
    if score >= 70:
        return "Good", "Improve a few technical skills."
    if score >= 60:
        return "Average", "Needs additional preparation."
    return "Beginner", "Strong upskilling recommended."


def learning_priority(missing_skills: list[str], category: str) -> dict[str, list[str]]:
    """
    Prioritize missing skills: a skill central to the target
    career (in ROLE_DATABASE) is High priority; anything else
    surfaced is Medium.
    """

    core_skills = {skill.lower() for skill in recommend_skills(category)}

    priority = {"High": [], "Medium": [], "Low": []}

    for skill in missing_skills:
        if skill.lower() in core_skills:
            priority["High"].append(skill)
        else:
            priority["Medium"].append(skill)

    return priority


def future_growth(category: str) -> list[str]:
    """A few longer-horizon growth suggestions per category."""

    growth = {
        "Data Science": ["Master Deep Learning", "Learn NLP", "Study MLOps", "Explore Generative AI"],
        "Java Developer": ["Learn Cloud Deployment", "Master System Design", "Learn Microservices"],
        "Python Developer": ["Learn Cloud Computing", "Master System Design", "Contribute to Open Source"],
        "DevOps Engineer": ["Learn Multi-Cloud", "Master Kubernetes Operators", "Study Site Reliability Engineering"],
        "Web Designing": ["Learn TypeScript", "Master Accessibility (a11y)", "Explore Next.js"],
        "Network Security Engineer": ["Cloud Security", "Threat Intelligence", "Digital Forensics"],
        "Business Analyst": ["Learn Data Storytelling", "Master Agile/Scrum", "Explore Product Management"],
    }

    return growth.get(
        category,
        ["Deepen core technical skills", "Build a portfolio project", "Pursue a relevant certification"],
    )


def generate_career_engine(category: str, detected_skills: list[str]) -> dict:
    """The single entry point app.py calls for the full career engine output."""

    report = career_report(category, detected_skills)
    readiness = career_readiness(report["Skill Completion"])
    priority = learning_priority(report["Missing Skills"], category)
    growth = future_growth(category)

    return {
        "Report": report,
        "Career Readiness": readiness,
        "Learning Priority": priority,
        "Future Growth": growth,
    }


# =========================================================
# STREAMLIT DISPLAY
# =========================================================

def display_career_report(report: dict) -> None:
    st.subheader("🎯 Career Recommendations")

    st.write("**Recommended Roles**")
    st.write(", ".join(report["Recommended Roles"]) or "—")

    st.write("**Skills To Learn**")
    st.write(", ".join(report["Missing Skills"]) or "None — great coverage!")

    st.write("**Certifications**")
    st.write(", ".join(report["Certifications"]) or "—")

    st.write("**Hiring Companies**")
    st.write(", ".join(report["Companies"]) or "—")

    st.write("**Estimated Salary Range**")
    st.success(report["Salary"])

    st.write("**Learning Platforms**")
    st.write(", ".join(report["Learning Platforms"]) or "—")

    st.write("**Career Roadmap**")
    st.write(" → ".join(report["Roadmap"]) or "—")


def display_learning_priority(priority: dict[str, list[str]]) -> None:
    st.subheader("📚 Learning Priority")

    for level in ("High", "Medium", "Low"):
        with st.expander(level):
            if not priority[level]:
                st.success("Nothing here — you're covered.")
            else:
                for skill in priority[level]:
                    st.write(f"• {skill}")
