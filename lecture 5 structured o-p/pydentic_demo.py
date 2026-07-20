from pydantic import BaseModel, EmailStr
from typing import Optional

class Student(BaseModel):
    name: str = 'surya'
    age: Optional[int] = None
    email: EmailStr
    
new_student = {'age':21,'email': 'hello@xyz.in'}

student = Student(**new_student)
print(student)